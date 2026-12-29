#![forbid(unsafe_code)]

mod embeddings;
mod history;
pub mod text;

use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use futures_util::stream::Stream;
use malleus_chat::{Chat, RenderOptions, StreamDecoder};
use malleus_embed::Embedder;
use malleus_sched::{
    Catalog, Engine, Event, Finish, FinishReason, ModelSpec, ModelState, RepeatGuard, Request, Sampling,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use text::{
    ChannelSplitter, Delta, Dialect, HY_THINK_END, MessageSplitter, holdback, openai_tool_calls, parse_channel_output,
    parse_message_output, parse_message_output_prefilled, parse_output_in,
};
use tokio::sync::broadcast;
use tokio::sync::mpsc;

pub struct Config {
    pub api_key: Option<String>,
    pub default_thinking: bool,
    pub max_tokens_default: usize,
}

pub struct AppState {
    pub engine: Engine,
    pub catalog: Arc<Catalog>,
    /// Tokenizer and chat template of every catalog entry, loaded once at startup.
    pub chats: HashMap<Arc<str>, Arc<Chat>>,
    /// The model of `/v1/embeddings`, when one is served.
    pub embedder: Option<Arc<Embedder>>,
    /// One group of texts at a time on the embedding threads, first come first served.
    embed_turn: tokio::sync::Semaphore,
    pub cfg: Config,
    counter: AtomicU64,
}

type Shared = Arc<AppState>;

pub fn router(
    engine: Engine,
    catalog: Arc<Catalog>,
    chats: HashMap<Arc<str>, Arc<Chat>>,
    embedder: Option<Arc<Embedder>>,
    cfg: Config,
) -> Router {
    let st = Arc::new(AppState {
        engine,
        catalog,
        chats,
        embedder,
        embed_turn: tokio::sync::Semaphore::new(1),
        cfg,
        counter: AtomicU64::new(0),
    });
    Router::new()
        .route("/", get(landing))
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        // The router-shaped catalog that model-management clients (pi's `/llama`, `llama.cpp` clients) speak: the
        // same models as `/v1/models`, with the status and the load and unload controls next to them.
        .route("/models", get(router_models).post(router_download))
        .route("/models/load", post(router_load))
        .route("/models/unload", post(router_unload))
        .route("/models/sse", get(router_sse))
        .route("/props", get(router_props))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings::embeddings))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(st)
}

#[derive(Debug)]
struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({ "error": { "message": self.1, "type": "invalid_request_error" } });
        (self.0, Json(body)).into_response()
    }
}

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}

fn not_found(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::NOT_FOUND, msg.into())
}

/// The catalog entry and tokenizer a request selects. The id is resolved against the catalog only: a request body
/// never names a filesystem path.
#[derive(Clone)]
struct Resolved {
    spec: Arc<ModelSpec>,
    chat: Arc<Chat>,
}

fn available(st: &AppState) -> String {
    st.catalog
        .entries()
        .iter()
        .map(|s| s.id.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// `model` from the request body: absent uses the default, a known id or alias selects that model, anything else is
/// a 404 with the list. The tokenizer is part of the resolution so every later step uses the selected model's one.
fn resolve_model(st: &AppState, body: &Value) -> Result<Resolved, ApiError> {
    let requested = body["model"].as_str().filter(|s| !s.is_empty());
    if let Some(e) = &st.embedder
        && requested == Some(e.id.as_str())
    {
        return Err(bad(format!("`{}` is an embedding model: use /v1/embeddings", e.id)));
    }
    let spec = match requested {
        Some(id) => st
            .catalog
            .get(id)
            .ok_or_else(|| not_found(format!("model `{id}` is not available; models: {}", available(st))))?,
        None => st.catalog.default().ok_or_else(|| {
            bad(format!(
                "the request does not name a model and the server has no default; models: {}",
                available(st)
            ))
        })?,
    };
    let chat = st.chats.get(&spec.id).cloned().ok_or_else(|| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("tokenizer of `{}` is missing", spec.id),
        )
    })?;
    Ok(Resolved { spec, chat })
}

fn check_auth(st: &AppState, h: &HeaderMap) -> Result<(), ApiError> {
    let Some(key) = &st.cfg.api_key else { return Ok(()) };
    let bearer = h
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let xkey = h.get("x-api-key").and_then(|v| v.to_str().ok());
    if bearer == Some(key.as_str()) || xkey == Some(key.as_str()) {
        Ok(())
    } else {
        Err(ApiError(StatusCode::UNAUTHORIZED, "invalid API key".into()))
    }
}

/// What an unauthenticated visitor gets when the server has an API key: the wordmark, nothing else. No model name,
/// no endpoint list, no hint that a key is configured.
const LOGO: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Malleus</title>
<style>
html,body{height:100%;margin:0}
body{display:flex;align-items:center;justify-content:center;background:#fff;color:#1b1b1b;
font-family:system-ui,-apple-system,Segoe UI,sans-serif}
h1{font-size:2.6rem;font-weight:600;letter-spacing:-.03em;margin:0}
</style></head>
<body><h1>Malleus</h1></body></html>
"#;

/// Landing page on `/`: one self-contained HTML page, no external assets, so opening the container's address in a
/// browser says what is running instead of answering 404. The API itself stays under `/v1`.
///
/// The endpoints and the model name are for an authenticated client only: the full page is what a request that
/// carries the configured key gets, and the wordmark is everything else. That includes the case where the server has
/// no key at all — there is no session that could present one, so the page stays the wordmark. Browsers do not send an
/// `Authorization` header on a plain visit, so an operator sees the logo; clients send `Bearer` and get the list.
async fn landing(State(st): State<Shared>, headers: HeaderMap) -> Html<String> {
    let authenticated = st.cfg.api_key.is_some() && check_auth(&st, &headers).is_ok();
    if !authenticated {
        return Html(LOGO.to_string());
    }
    fn esc(s: &str) -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    }
    let count = st.catalog.entries().len();
    let models = st
        .catalog
        .entries()
        .iter()
        .map(|s| format!("<code>{}</code>", esc(&s.id)))
        .collect::<Vec<_>>()
        .join(", ");
    let default = st
        .catalog
        .default()
        .map(|s| format!("; the default is <code>{}</code>", esc(&s.id)))
        .unwrap_or_default();
    Html(format!(
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Malleus</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:42rem;margin:4rem auto;padding:0 1.2rem;
line-height:1.6;color:#1b1b1b;background:#fff}}
h1{{font-size:2.1rem;margin:0 0 .2rem;letter-spacing:-.02em}}
p.sub{{color:#666;margin:0 0 1.6rem}}
code{{background:#f2f2f2;padding:.1rem .35rem;border-radius:4px;font-size:.92em}}
li{{margin:.25rem 0}} ul{{padding-left:1.2rem}}
footer{{margin-top:2.5rem;color:#888;font-size:.85rem;border-top:1px solid #eee;padding-top:1rem}}
</style></head>
<body>
<h1>Malleus</h1>
<p class="sub">Open-source LLM inference engine for AMD RDNA 3.5 APUs (gfx1150 and gfx1151).</p>
<p>Serving {count} model(s) on this port{default}: {models}. The API is OpenAI-compatible and lives under <code>/v1</code>:</p>
<ul>
<li><code>GET /health</code> &mdash; liveness, loaded model and queue depth</li>
<li><code>GET /v1/models</code> &mdash; the models available here</li>
<li><code>GET /models</code> &mdash; the same catalog with per-model status, plus <code>/models/load</code>, <code>/models/unload</code> and <code>/models/sse</code></li>
<li><code>POST /v1/chat/completions</code> &mdash; chat, OpenAI schema (streaming, tools)</li>
<li><code>POST /v1/embeddings</code> &mdash; text embeddings, OpenAI schema (when an embedding model is served)</li>
<li><code>POST /v1/messages</code> &mdash; chat, Anthropic schema</li>
<li><code>POST /v1/messages/count_tokens</code> &mdash; token counting</li>
</ul>
<footer>Runs entirely on the GPU the container was given. No outbound network connections.</footer>
</body></html>
"#
    ))
}

async fn health(State(st): State<Shared>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "queued": st.engine.queued.load(Ordering::Relaxed),
        "model": st.engine.loaded().map(|s| s.id.to_string()),
        "loading": st.engine.loading().map(|s| s.id.to_string()),
        "embedding_model": st.embedder.as_ref().map(|e| e.id.clone()),
    }))
}

fn model_json(spec: &ModelSpec) -> Value {
    json!({
        "id": spec.id.as_ref(),
        "object": "model",
        "owned_by": "malleus",
        "context_length": spec.ctx,
    })
}

async fn models(State(st): State<Shared>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    Ok(Json(json!({
        "object": "list",
        "data": st
            .catalog
            .entries()
            .iter()
            .map(|s| model_json(s))
            .chain(st.embedder.iter().map(|e| embeddings::model_json(e)))
            .collect::<Vec<_>>(),
    })))
}

async fn model(
    State(st): State<Shared>,
    h: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    if let Some(e) = st.embedder.as_ref().filter(|e| e.id == id) {
        return Ok(Json(embeddings::model_json(e)));
    }
    let spec = st
        .catalog
        .get(&id)
        .ok_or_else(|| not_found(format!("model `{id}` is not available; models: {}", available(&st))))?;
    Ok(Json(model_json(&spec)))
}

/// What the router catalog says about the engine, read once per HTTP request so every entry of one answer agrees.
struct RouterStatus {
    loaded: Option<Arc<str>>,
    loading: Option<Arc<str>>,
    failure: Option<(Arc<str>, String)>,
}

impl RouterStatus {
    fn of(engine: &Engine) -> Self {
        let status = engine.status();
        RouterStatus {
            loaded: status.loaded().map(|s| s.id.clone()),
            loading: status.loading().map(|s| s.id.clone()),
            failure: status.failure().and_then(|f| match f.state {
                ModelState::Failed(message) => Some((f.id, message)),
                _ => None,
            }),
        }
    }

    /// The status of one entry. A failed load is reported for the id it failed for: another entry must not look
    /// broken because of it.
    fn value(&self, id: &str) -> Value {
        if self.loaded.as_deref() == Some(id) {
            json!({ "value": "loaded" })
        } else if self.loading.as_deref() == Some(id) {
            json!({ "value": "loading" })
        } else if self.failure.as_ref().is_some_and(|(failed, _)| failed.as_ref() == id) {
            let message = &self.failure.as_ref().expect("checked above").1;
            json!({ "value": "failed", "failed": true, "message": message })
        } else {
            json!({ "value": "unloaded" })
        }
    }
}

/// The image placeholder the tokenizer knows: Qwen and the models carried so far spell it `<|image_pad|>`, Hy4
/// spells it `<｜hy_image▁pad:opensource｜>` (the token its own chat template writes).
fn image_pad_id(chat: &Chat) -> Option<u32> {
    // The token each family's template leaves for the pixels: the carried Qwen/Hy4 models write one placeholder per
    // merged patch, Inkling-2 writes one `<|unused_200054|>` that its processor expands into one token per 40x40 tile
    // (the hub config does not name it, so the tokenizer is where it comes from).
    [
        "<|image_pad|>",
        "<\u{ff5c}hy_image\u{2581}pad:opensource\u{ff5c}>",
        "<|unused_200054|>",
        // NemoChonk (Mistral's Tekken): one `[IMG]` per image, expanded into its rows by the scheduler
        "[IMG]",
    ]
    .iter()
    .find_map(|t| chat.token_id(t))
}

/// One catalog entry in the router shape. It carries the OpenAI fields too, so a client can read either catalog the
/// same way; `meta.n_ctx` is the context this server serves the model with, which is also the only training window
/// this engine knows (it does not read the checkpoint's own `max_position_embeddings`).
fn router_entry(st: &AppState, spec: &ModelSpec, status: &RouterStatus) -> Value {
    let vision = st.chats.get(&spec.id).is_some_and(|c| image_pad_id(c).is_some());
    json!({
        "id": spec.id.as_ref(),
        "object": "model",
        "owned_by": "malleus",
        "context_length": spec.ctx,
        "status": status.value(&spec.id),
        // Every entry is a file in the models directory and this server downloads nothing, so the source is always
        // a preset: the one kind a client may load and unload at will.
        "source": "preset",
        "meta": { "n_ctx": spec.ctx, "n_ctx_train": spec.ctx },
        "architecture": {
            "input_modalities": if vision { json!(["text", "image"]) } else { json!(["text"]) },
            "output_modalities": ["text"],
        },
    })
}

/// The command a load or an unload names its model with. Required: these endpoints control one model, they do not
/// guess which one the caller meant.
fn router_model(st: &AppState, body: &Value) -> Result<Arc<ModelSpec>, ApiError> {
    let id = body["model"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad("the request does not name a `model`"))?;
    st.catalog
        .get(id)
        .ok_or_else(|| not_found(format!("model `{id}` is not available; models: {}", available(st))))
}

async fn router_models(State(st): State<Shared>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    let status = RouterStatus::of(&st.engine);
    Ok(Json(json!({
        "object": "list",
        "data": st
            .catalog
            .entries()
            .iter()
            .map(|s| router_entry(&st, s, &status))
            .chain(st.embedder.iter().map(|e| embeddings::router_entry(e)))
            .collect::<Vec<_>>(),
    })))
}

/// The per-model properties clients read without loading anything: the chat template (a template with
/// `enable_thinking` is how they learn the model takes a reasoning flag) and whether an unloaded model may be routed
/// to. Never: a load here is always explicit, because it costs a minute of disk and all of the device memory.
#[derive(serde::Deserialize)]
struct PropsQuery {
    model: Option<String>,
}

async fn router_props(
    State(st): State<Shared>,
    h: HeaderMap,
    Query(q): Query<PropsQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    let spec = match q.model.as_deref().filter(|s| !s.is_empty()) {
        Some(id) => st
            .catalog
            .get(id)
            .ok_or_else(|| not_found(format!("model `{id}` is not available; models: {}", available(&st))))?,
        None => st.catalog.default().ok_or_else(|| {
            bad(format!(
                "the request does not name a model and the server has no default; models: {}",
                available(&st)
            ))
        })?,
    };
    let chat = st.chats.get(&spec.id).ok_or_else(|| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("tokenizer of `{}` is missing", spec.id),
        )
    })?;
    Ok(Json(json!({
        "model": spec.id.as_ref(),
        "models_autoload": false,
        "chat_template": chat.template(),
    })))
}

/// Queues a load and answers at once: the load itself takes far longer than a client keeps the request open, so the
/// caller follows the entry's `status` on `/models`. Idempotent when the model is already resident.
async fn router_load(State(st): State<Shared>, h: HeaderMap, Json(body): Json<Value>) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    let spec = router_model(&st, &body)?;
    if st.engine.loaded().is_some_and(|m| m.id == spec.id) {
        return Ok(Json(
            json!({ "success": true, "model": spec.id.as_ref(), "status": "loaded" }),
        ));
    }
    st.engine
        .load(spec.clone())
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    Ok(Json(
        json!({ "success": true, "model": spec.id.as_ref(), "status": "loading" }),
    ))
}

/// Queues the drop of the resident model. Queued behind the request in flight, if any, so an unload never cuts a
/// generation off; the caller polls `/models` until the entry says `unloaded`.
async fn router_unload(
    State(st): State<Shared>,
    h: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    let spec = router_model(&st, &body)?;
    st.engine
        .unload(spec.id.clone())
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    Ok(Json(json!({ "success": true, "model": spec.id.as_ref() })))
}

/// A download request. This engine serves files that were converted on disk and has no network of its own, so the
/// honest answer is what to do instead: a 404 would read as a missing endpoint.
async fn router_download(State(st): State<Shared>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    Err(ApiError(
        StatusCode::NOT_IMPLEMENTED,
        "this server does not download models: run `malleus convert` on the checkpoint and put the .malleus file in \
         the models directory (MALLEUS_MODELS_DIR), then reload the catalog"
            .to_string(),
    ))
}

/// The load and unload transitions as server-sent events, one frame per change after the subscription. No snapshot
/// of the current state on connect, deliberately: a client that has just asked for a load cannot tell a replayed
/// `unloaded` from the failure of that load, and closes it as one. The catalog is the snapshot. A reader that falls
/// behind is skipped rather than blocked: its next `/models` poll is authoritative.
async fn router_sse(State(st): State<Shared>, h: HeaderMap) -> Result<Response, ApiError> {
    check_auth(&st, &h)?;
    let mut rx = st.engine.status().subscribe();
    let stream = async_stream(move |tx| async move {
        let send = |frame: String| tx.send(SseEvent::default().data(frame)).is_ok();
        loop {
            match rx.recv().await {
                Ok(event) => {
                    if !send(router_status_frame(&event.id, &status_value(&event.state))) {
                        return;
                    }
                }
                // A reader that fell behind skips what it missed: its next `/models` poll is authoritative.
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            }
        }
    });
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response())
}

fn status_value(state: &ModelState) -> Value {
    match state {
        ModelState::Loading => json!({ "value": "loading" }),
        ModelState::Loaded => json!({ "value": "loaded" }),
        ModelState::Unloaded => json!({ "value": "unloaded" }),
        ModelState::Failed(message) => json!({ "value": "failed", "failed": true, "message": message }),
    }
}

/// One `model_status` frame: the shape a watching client parses (`event`, `model`, `data.status`), with the failure
/// message only when there is one.
fn router_status_frame(id: &str, status: &Value) -> String {
    let mut data = json!({ "status": status["value"] });
    for key in ["failed", "message"] {
        if let Some(v) = status.get(key) {
            data[key] = v.clone();
        }
    }
    json!({ "event": "model_status", "model": id, "data": data }).to_string()
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn content_text(v: &Value, what: &str) -> Result<String, ApiError> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("text") | Some("input_text") | Some("output_text") => {
                        out.push_str(p["text"].as_str().unwrap_or(""))
                    }
                    Some("image_url") | Some("image") | Some("input_image") => {
                        return Err(bad("image input is not supported in this message"));
                    }
                    _ => return Err(bad(format!("unsupported content part in {what}"))),
                }
            }
            Ok(out)
        }
        _ => Err(bad(format!("invalid content in {what}"))),
    }
}

/// Raw bytes of an image part: a `data:` URL (OpenAI) or the base64 `source` of the Anthropic API.
fn image_bytes(p: &Value) -> Result<Vec<u8>, ApiError> {
    let url = p["image_url"]["url"]
        .as_str()
        .or(p["image_url"].as_str())
        .or(p["image"].as_str())
        .or(p["source"]["data"].as_str())
        .ok_or_else(|| bad("image part without a data: URL or a base64 source"))?;
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(bad(
            "image URLs are not fetched (no outbound connections); send a data: URL",
        ));
    }
    let b64 = url
        .strip_prefix("data:")
        .and_then(|s| s.split_once(','))
        .map_or(url, |(_, b)| b);
    base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| bad(format!("invalid base64 image: {e}")))
}

/// Content as the chat template expects it, plus the images it carries in order of appearance.
/// Text-only content is flattened to a string (the historic path); an array with images is kept as
/// an array so the Qwen template can emit `<|vision_start|><|image_pad|><|vision_end|>`.
fn content_parts(v: &Value, what: &str) -> Result<(Value, Vec<Vec<u8>>), ApiError> {
    match v {
        Value::Null | Value::String(_) => Ok((json!(content_text(v, what)?), vec![])),
        Value::Array(parts) => {
            let mut images = Vec::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("text") | Some("input_text") | Some("output_text") => {}
                    Some("image_url") | Some("image") | Some("input_image") => {
                        if what != "user" {
                            return Err(bad(format!("images are not supported in {what} messages")));
                        }
                        images.push(image_bytes(p)?);
                    }
                    _ => return Err(bad(format!("unsupported content part in {what}"))),
                }
            }
            if images.is_empty() {
                Ok((json!(content_text(v, what)?), vec![]))
            } else {
                Ok((v.clone(), images))
            }
        }
        _ => Err(bad(format!("invalid content in {what}"))),
    }
}

/// OpenAI messages -> chat template messages, plus the raw images the template will place.
fn openai_messages(msgs: &Value) -> Result<(Value, Vec<Vec<u8>>), ApiError> {
    let arr = msgs.as_array().ok_or_else(|| bad("messages must be an array"))?;
    let mut out = Vec::new();
    let mut images = Vec::new();
    for m in arr {
        let role = match m["role"].as_str().unwrap_or("") {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(bad(format!("unsupported role {r:?}"))),
        };
        let (content, imgs) = content_parts(&m["content"], role)?;
        images.extend(imgs);
        let mut o = json!({ "role": role, "content": content });
        // Muse's template matches a tool message to its assistant call by `tool_call_id` and names the
        // tool from the matching call (falling back to `name`); other templates read neither.
        if role == "tool" {
            if let Some(id) = m["tool_call_id"].as_str().filter(|i| !i.is_empty()) {
                o["tool_call_id"] = json!(id);
            }
            if let Some(n) = m["name"].as_str().filter(|n| !n.is_empty()) {
                o["name"] = json!(n);
            }
        }
        if let Some(r) = m["reasoning_content"].as_str() {
            o["reasoning_content"] = json!(r);
        }
        if let Some(tc) = m["tool_calls"].as_array() {
            let calls: Vec<Value> = tc
                .iter()
                .map(|c| {
                    let args = &c["function"]["arguments"];
                    let args = match args {
                        Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
                        v => v.clone(),
                    };
                    // Muse's template matches a tool message to its call by `tool_call_id` == the
                    // call's `id`; other templates read only `function.*`, so the field is inert there.
                    let mut call = json!({ "function": { "name": c["function"]["name"], "arguments": args } });
                    if let Some(id) = c["id"].as_str().filter(|i| !i.is_empty()) {
                        call["id"] = json!(id);
                    }
                    call
                })
                .collect();
            o["tool_calls"] = json!(calls);
        }
        out.push(o);
    }
    Ok((Value::Array(out), images))
}

fn anthropic_messages_to_template(body: &Value) -> Result<(Value, Vec<Vec<u8>>), ApiError> {
    let mut out = Vec::new();
    let mut images = Vec::new();
    match &body["system"] {
        Value::Null => {}
        s => out.push(json!({ "role": "system", "content": content_text(s, "system")? })),
    }
    for m in body["messages"]
        .as_array()
        .ok_or_else(|| bad("messages must be an array"))?
    {
        let role = m["role"].as_str().unwrap_or("");
        let blocks = match &m["content"] {
            Value::String(s) => vec![json!({ "type": "text", "text": s })],
            Value::Array(a) => a.clone(),
            _ => return Err(bad("invalid message content")),
        };
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut parts = Vec::new();
        let mut has_image = false;
        for b in &blocks {
            match b["type"].as_str().unwrap_or("") {
                "text" => {
                    let t = b["text"].as_str().unwrap_or("");
                    text.push_str(t);
                    parts.push(json!({ "type": "text", "text": t }));
                }
                "thinking" => reasoning.push_str(b["thinking"].as_str().unwrap_or("")),
                "redacted_thinking" => {}
                "tool_use" => calls.push(json!({ "function": { "name": b["name"], "arguments": b["input"] } })),
                "tool_result" => {
                    if has_image {
                        return Err(bad("images mixed with tool results are not supported"));
                    }
                    if !text.is_empty() {
                        out.push(json!({ "role": role, "content": std::mem::take(&mut text) }));
                        parts.clear();
                    }
                    let c = match &b["content"] {
                        Value::Array(a) => {
                            let only_text: Vec<Value> = a.iter().filter(|x| x["type"] == "text").cloned().collect();
                            content_text(&Value::Array(only_text), "tool_result")?
                        }
                        v => content_text(v, "tool_result")?,
                    };
                    out.push(json!({ "role": "tool", "content": c }));
                }
                "image" => {
                    if role != "user" {
                        return Err(bad("images are only supported in user messages"));
                    }
                    has_image = true;
                    images.push(image_bytes(b)?);
                    parts.push(b.clone());
                }
                t => return Err(bad(format!("unsupported content block {t:?}"))),
            }
        }
        if role == "assistant" {
            if has_image {
                return Err(bad("images are only supported in user messages"));
            }
            let mut o = json!({ "role": "assistant", "content": text });
            if !reasoning.is_empty() {
                o["reasoning_content"] = json!(reasoning);
            }
            if !calls.is_empty() {
                o["tool_calls"] = json!(calls);
            }
            out.push(o);
        } else if has_image {
            out.push(json!({ "role": role, "content": Value::Array(parts) }));
        } else if !text.is_empty() {
            out.push(json!({ "role": role, "content": text }));
        }
    }
    Ok((Value::Array(out), images))
}

#[derive(Clone)]
struct Prepared {
    ids: Vec<u32>,
    /// Token sequences prompt lookup may draft from besides the prompt itself: the original text of the recent
    /// messages, with the line numbers and the JSON escapes a tool result arrives with removed (see `original_text`).
    drafts: Vec<Vec<u32>>,
    images: Vec<Vec<u8>>,
    image_token: Option<u32>,
    thinking: bool,
    tools: bool,
    /// The declared parameter types of the request's tools, which decide how a tool call's values are read.
    schemas: text::ToolSchemas,
    /// The output is written in message tokens (`<|content_thinking|>`, `<|content_text|>`,
    /// `<|content_invoke_tool_json|>`, Inkling-2) instead of the `thinking` block and the XML tool calls.
    msg: bool,
    /// The output is written in recipient-addressed channels (`<|start|>assistant to=…<|message|>`, Muse Glimmer).
    channel: bool,
    /// The tags of the XML turn: Qwen's, or Hy4's `:opensource` ones (#354).
    dialect: Dialect,
    /// The prompt ends inside a text segment: the request asked thinking off and the template only offers a level, so
    /// the renderer closed the reasoning block itself (`malleus_chat::Chat::generation_suffix`). The output then
    /// starts with the text, with no segment token, and the parser has to know it.
    no_think_prefill: bool,
    /// Trailing prompt tokens that the next turn of the same conversation does not reproduce: the ones
    /// `Chat::generation_suffix` appended. A prompt snapshot taken inside them can never be restored, so the
    /// scheduler is asked for one in front of them instead.
    tail: usize,
    max_tokens: usize,
    sampling: Sampling,
    stops: Vec<String>,
    /// Per-token log-probabilities in the response (OpenAI `logprobs` / completions `logprobs: int`);
    /// false keeps the engine path byte-identical to today.
    logprobs: bool,
    /// Number of top alternatives per token, capped at 20 like OpenAI; 0 = none.
    top_logprobs: usize,
    /// Tokens the reasoning may take before the API closes it (#317); None when the request set no budget below
    /// `max_tokens`, or its reasoning is not a `<think>` block the prompt opened.
    think_budget: Option<usize>,
}

/// Token sequences of the message texts as the model will write them back. An agent reads a file through a
/// line-numbered or JSON-escaped rendering and then rewrites the file without either, so a prompt lookup that only
/// sees the prompt's own tokens can never match what it is about to copy. Capped: the last few messages, 8k tokens
/// each and 16k in total, because this is drafted from, not attended to.
fn draft_sources(chat: &Chat, messages: &Value) -> Vec<Vec<u32>> {
    const PER: usize = 8192;
    const TOTAL: usize = 16384;
    let mut out: Vec<Vec<u32>> = vec![];
    let mut left = TOTAL;
    let Some(msgs) = messages.as_array() else { return out };
    for m in msgs.iter().rev().take(6) {
        if left == 0 {
            break;
        }
        let text = match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(a) => a
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n"),
            _ => continue,
        };
        let norm = original_text(&text);
        if norm.trim().is_empty() {
            continue;
        }
        let Ok(mut ids) = chat.encode(&norm) else { continue };
        ids.truncate(left.min(PER));
        if ids.len() > 8 {
            left -= ids.len();
            out.push(ids);
        }
    }
    out
}

/// The text a tool result stands for: JSON escapes resolved, then a leading `NNN→` / `NNN:` / `NNN\t` / `NNN| ` line
/// prefix removed (the forms `cat -n`, `sed =`, GitHub and the usual editors produce). Anything else is left alone,
/// and a wrong reduction only costs drafts, never correctness: every draft is verified against the model's logits.
fn original_text(s: &str) -> String {
    let unescaped = if s.contains("\\n") || s.contains("\\\"") || s.contains("\\u") {
        unescape(s)
    } else {
        s.to_string()
    };
    let mut out = String::with_capacity(unescaped.len());
    for line in unescaped.split_inclusive('\n') {
        let (body, nl) = match line.strip_suffix('\n') {
            Some(b) => (b, "\n"),
            None => (line, ""),
        };
        let digits = body.trim_start();
        let n = digits.len() - digits.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let rest = &digits[n..];
        let sep = rest.starts_with('→')
            || rest.starts_with('|')
            || rest.starts_with(':')
            || rest.starts_with('\t')
            || (rest.starts_with(' ') && n > 0);
        if n > 0 && n <= 6 && sep {
            let rest = rest.trim_start_matches(['→', '|', ':', '\t', ' ']);
            out.push_str(rest);
        } else {
            out.push_str(body);
        }
        out.push_str(nl);
    }
    out
}

/// JSON string escapes resolved (`\n`, `\t`, `\r`, `\"`, `\\` and `\uXXXX`); an unknown escape is kept verbatim.
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('/') => out.push('/'),
            Some('u') => {
                let hex: String = it.by_ref().take(4).collect();
                match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    Some(c) => out.push(c),
                    None => {
                        out.push_str("\\u");
                        out.push_str(&hex);
                    }
                }
            }
            Some(o) => {
                out.push('\\');
                out.push(o);
            }
            None => out.push('\\'),
        }
    }
    out
}

fn prepare(
    st: &AppState,
    chat: &Chat,
    spec: &ModelSpec,
    messages: &Value,
    images: Vec<Vec<u8>>,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    body: &Value,
    max_tokens: Option<u64>,
) -> Result<Prepared, ApiError> {
    let ctx = spec.ctx;
    let tools = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let tools_conv = tools.map(|t| {
        Value::Array(
            t.as_array()
                .unwrap()
                .iter()
                .map(|x| {
                    if x.get("function").is_some() {
                        x.clone()
                    } else {
                        json!({ "type": "function", "function": { "name": x["name"], "description": x["description"], "parameters": x["input_schema"] } })
                    }
                })
                .collect(),
        )
    });
    let preserve_thinking = history::preserve_thinking(body);
    let tidied = history::tidy(messages);
    let messages = tidied.as_ref().unwrap_or(messages);
    let opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(thinking),
        preserve_thinking,
        reasoning_effort: effort,
        tools: tools_conv.as_ref(),
    };
    let prompt = chat
        .render(messages, &opts)
        .map_err(|e| bad(format!("chat template: {e:#}")))?;
    let ids = chat.encode(&prompt).map_err(|e| bad(format!("{e:#}")))?;
    // The renderer may have closed the reasoning block itself (see `Chat::generation_suffix`): those trailing tokens
    // are not part of the conversation, so the next turn does not reproduce them and the prompt cache has to stop in
    // front of them. The tokenizer splits on the added tokens the suffix is made of, so the ids of the prompt end
    // with the ids of the suffix; should that ever stop holding, no snapshot is trimmed rather than a wrong one taken.
    let suffix = chat.generation_suffix(&opts);
    let tail = if suffix.is_empty() {
        0
    } else {
        let ids_suffix = chat.encode(suffix).map_err(|e| bad(format!("{e:#}")))?;
        if ids.ends_with(&ids_suffix) {
            ids_suffix.len()
        } else {
            0
        }
    };
    // Opt-in: the normalization is correct and wired (a 5-token lookup chain comes out of it) but at the
    // round depth this engine verifies today it buys nothing, and tokenizing the recent messages costs a few ms on
    // every request. MALLEUS_LOOKUP_NORM=1 turns it on for a measurement.
    let drafts = if std::env::var("MALLEUS_LOOKUP_NORM").is_ok_and(|v| v == "1") {
        draft_sources(chat, messages)
    } else {
        vec![]
    };
    if ids.len() >= ctx {
        return Err(bad(format!("prompt has {} tokens, context is {ctx}", ids.len())));
    }
    let image_token = if images.is_empty() {
        None
    } else {
        Some(image_pad_id(chat).ok_or_else(|| bad("tokenizer has no image placeholder token"))?)
    };
    let left = ctx - ids.len();
    let max_tokens = (max_tokens.unwrap_or(st.cfg.max_tokens_default as u64) as usize).clamp(1, left);
    let mut sampling = sampling_from(body, thinking, &spec.sampling);
    if thinking && suffix.is_empty() && !chat.has_message_tokens() {
        sampling.repeat_guard = repeat_guard(body, &spec.sampling, chat);
    }
    let stops = stops_from(body);
    let think_budget = (thinking && suffix.is_empty() && !chat.has_message_tokens())
        .then(|| reasoning_budget(body))
        .flatten()
        .filter(|&b| b < max_tokens);
    Ok(Prepared {
        ids,
        drafts,
        images,
        image_token,
        thinking,
        tools: tools.is_some(),
        schemas: text::ToolSchemas::from_tools(tools_conv.as_ref()),
        msg: chat.has_message_tokens(),
        channel: chat.has_channel_tokens(),
        dialect: dialect(chat),
        no_think_prefill: !suffix.is_empty(),
        tail,
        max_tokens,
        sampling,
        stops,
        logprobs: logprobs(body),
        top_logprobs: top_logprobs(body),
        think_budget,
    })
}

/// The reasoning budget a request asks for, in either dialect: OpenAI-style `reasoning.max_tokens` or
/// Anthropic-style `thinking.budget_tokens`.
/// The reasoning budget a request asks for: `reasoning.max_tokens` (OpenAI), `thinking.budget_tokens` (Anthropic), or
/// the top-level field a coding agent sends to an OpenAI-compatible server (#349): `thinking_token_budget` (vLLM),
/// `thinking_budget` (Qwen, SGLang), `thinking_budget_tokens` (llama.cpp). A negative value is llama.cpp's
/// "unlimited", so no budget, and it does not fall through to the next name.
fn reasoning_budget(body: &Value) -> Option<usize> {
    [
        &body["reasoning"]["max_tokens"],
        &body["thinking"]["budget_tokens"],
        &body["thinking_token_budget"],
        &body["thinking_budget"],
        &body["thinking_budget_tokens"],
    ]
    .into_iter()
    .find(|v| v.is_number())
    .and_then(Value::as_u64)
    .map(|b| b as usize)
}

/// Appended when the budget runs out inside the reasoning: a reason to stop, then the tag, so the model answers (#317).
fn budget_close(d: Dialect) -> String {
    format!(
        "\n\nThe reasoning budget is spent, so I answer now with what I have.\n{}\n\n",
        d.think_end()
    )
}

/// The tags a model writes its XML turn with: a tokenizer that has Hy4's closing tag is Hy4 (#354).
fn dialect(chat: &Chat) -> Dialect {
    if chat.token_id(HY_THINK_END).is_some() {
        Dialect::Hy4
    } else if chat.token_id(text::MI_THINK_END).is_some() && chat.token_id(text::MI_CALL).is_some() {
        Dialect::Mistral
    } else {
        Dialect::Qwen
    }
}

/// Sampling parameters the way an OpenAI-style body asks for them; `thinking` picks the temperature/top_p defaults.
/// The request's sampling: what the body sets, else the model's defaults (`SamplingDefaults`: its
/// `generation_config`, then the operator's environment), else the built-in values — a Qwen thinking recipe, kept
/// for files that declare none.
fn sampling_from(body: &Value, thinking: bool, d: &malleus_sched::catalog::SamplingDefaults) -> Sampling {
    let f = |k: &str, d: f32| body[k].as_f64().map_or(d, |x| x as f32);
    Sampling {
        temperature: f("temperature", d.temperature.unwrap_or(if thinking { 0.6 } else { 0.7 })),
        top_p: f("top_p", d.top_p.unwrap_or(if thinking { 0.95 } else { 0.8 })),
        top_k: body["top_k"].as_u64().map_or(d.top_k.unwrap_or(20), |k| k as usize),
        min_p: f("min_p", d.min_p.unwrap_or(0.0)),
        seed: body["seed"].as_u64().unwrap_or_else(now),
        // Repetition control. `repeat_penalty`/`repeat_last_n` are llama.cpp's names, the other two are OpenAI's;
        // absent or at their defaults they change nothing.
        repeat_penalty: f("repeat_penalty", d.repeat_penalty.unwrap_or(1.0)),
        repeat_last_n: body["repeat_last_n"].as_u64().unwrap_or(64) as usize,
        frequency_penalty: f("frequency_penalty", d.frequency_penalty.unwrap_or(0.0)),
        presence_penalty: f("presence_penalty", d.presence_penalty.unwrap_or(0.0)),
        repeat_guard: None,
    }
}

/// The sequence-repeat penalty for a reasoning written in a `<think>` block (#341): the request's `dry_*`, else the
/// operator's `MALLEUS_DRY_*`; off unless a multiplier above 0 is set.
fn repeat_guard(body: &Value, d: &malleus_sched::catalog::SamplingDefaults, chat: &Chat) -> Option<RepeatGuard> {
    let multiplier = body["dry_multiplier"]
        .as_f64()
        .map(|x| x as f32)
        .or(d.guard_multiplier)
        .filter(|m| *m > 0.0)?;
    Some(RepeatGuard {
        multiplier,
        base: body["dry_base"]
            .as_f64()
            .map(|x| x as f32)
            .or(d.guard_base)
            .unwrap_or(1.75),
        allowed: body["dry_allowed_length"]
            .as_u64()
            .map(|x| x as usize)
            .or(d.guard_allowed)
            .unwrap_or(32)
            .max(1),
        open: chat.token_id(dialect(chat).think_open())?,
        close: chat.token_id(dialect(chat).think_end())?,
    })
}

fn stops_from(body: &Value) -> Vec<String> {
    match body.get("stop").or(body.get("stop_sequences")) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => vec![],
    }
}

/// OpenAI `logprobs` (chat: a boolean; the raw /v1/completions path is parsed separately).
fn logprobs(body: &Value) -> bool {
    let top = top_logprobs(body);
    body["logprobs"].as_bool().unwrap_or(false) || top > 0
}

/// Number of top alternatives requested, capped at 20 like OpenAI.
fn top_logprobs(body: &Value) -> usize {
    body["top_logprobs"].as_u64().unwrap_or(0).min(20) as usize
}

struct CancelGuard(Arc<AtomicBool>);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Decoded generation stream: yields text pieces; stops at stop strings.
struct Gen {
    rx: mpsc::UnboundedReceiver<Event>,
    guard: CancelGuard,
    dec: StreamDecoder,
    text: String,
    stops: Vec<String>,
    stopped_by_string: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    /// Whether the request asked for per-token log-probabilities.
    logprobs_on: bool,
    /// The log-probability entries of the tokens consumed since the last piece was delivered, in order.
    logprobs: Vec<Logprob>,
    /// Set while a reasoning budget is pending: the first request stops at the budget and this one goes on (#317).
    cont: Option<Continuation>,
    /// Tokens and seconds of the first request, once a continuation runs: the usage covers both.
    first: Option<Finish>,
}

/// What a budgeted request needs to resume: a new request whose prompt is the old one plus everything generated,
/// which the scheduler continues from the session's live state (the prompt extends the tokens it holds).
struct Continuation {
    st: Shared,
    r: Resolved,
    p: Prepared,
    generated: Vec<u32>,
}

/// Submits `prompt` (the request's own, or it plus a budgeted reasoning and its continuation) for `max_tokens`.
fn submit(
    st: &AppState,
    r: &Resolved,
    p: &Prepared,
    prompt: Vec<u32>,
    max_tokens: usize,
) -> Result<(mpsc::UnboundedReceiver<Event>, Arc<AtomicBool>), ApiError> {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    st.engine
        .submit(Request {
            model: r.spec.clone(),
            prompt,
            drafts: p.drafts.clone(),
            images: p.images.clone(),
            image_token: p.image_token,
            max_tokens,
            sampling: p.sampling.clone(),
            stop_tokens: r.spec.eos.to_vec(),
            logprobs: p.logprobs,
            top_logprobs: p.top_logprobs,
            // Where the next turn of this conversation can start over: the last `<|im_start|>` of a template that
            // writes one (the qwen family), else the end of the conversation itself. Never past `tail`: the
            // trailing tokens a no-think request is pre-filled with are not part of the conversation, so a state
            // ending inside them is not a prefix of the next prompt and would only be restored never.
            snapshot_at: {
                let conv_end = p.ids.len() - p.tail;
                r.chat
                    .token_id("<|im_start|>")
                    .and_then(|b| p.ids[..conv_end].iter().rposition(|&t| t == b))
                    .filter(|&i| i > 0)
                    .or((p.tail > 0 && conv_end > 0).then_some(conv_end))
            },
            cancel: cancel.clone(),
            events: tx,
        })
        .map_err(|e| ApiError(StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;
    Ok((rx, cancel))
}

/// Log-probability data of one generated token (OpenAI `logprobs.content[i]` minus the text, resolved at serialization).
struct Logprob {
    id: u32,
    logprob: f64,
    /// `(id, logprob)` top alternatives, most likely first.
    top: Vec<(u32, f64)>,
}

enum Piece {
    Text {
        text: String,
        /// The log-probability entries of the tokens whose text this piece carries.
        logprobs: Vec<Logprob>,
    },
    Done {
        finish: Finish,
        /// Any log-probability entries not yet delivered with a text piece (generation ended before their text
        /// formed a complete piece, e.g. on a trailing byte-resolution).
        logprobs: Vec<Logprob>,
    },
}

impl Gen {
    fn start(st: &Shared, r: &Resolved, p: &Prepared) -> Result<Gen, ApiError> {
        let first_max = p.think_budget.unwrap_or(p.max_tokens);
        let (rx, cancel) = submit(st, r, p, p.ids.clone(), first_max)?;
        let cont = p.think_budget.map(|_| Continuation {
            st: st.clone(),
            r: r.clone(),
            p: p.clone(),
            generated: Vec::new(),
        });
        Ok(Gen {
            rx,
            guard: CancelGuard(cancel),
            dec: StreamDecoder::new(),
            text: String::new(),
            stops: p.stops.clone(),
            stopped_by_string: false,
            prompt_tokens: p.ids.len(),
            cached_tokens: 0,
            logprobs_on: p.logprobs,
            logprobs: Vec::new(),
            cont,
            first: None,
        })
    }

    /// The first request of a budgeted one ended at the budget: resume it, closing the reasoning when it is still
    /// open. Returns the text appended to the stream, if any.
    fn resume(&mut self, c: Continuation, f: &Finish) -> Result<Option<String>, ApiError> {
        let close = if self.text.contains(c.p.dialect.think_end()) {
            None
        } else {
            Some(budget_close(c.p.dialect))
        };
        let close_ids = match &close {
            Some(t) => {
                c.r.chat
                    .encode(t)
                    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            }
            None => vec![],
        };
        let used = c.generated.len() + close_ids.len();
        let left = c.p.max_tokens.saturating_sub(used);
        let mut prompt = c.p.ids.clone();
        prompt.extend_from_slice(&c.generated);
        prompt.extend_from_slice(&close_ids);
        let (rx, cancel) = submit(&c.st, &c.r, &c.p, prompt, left.max(1))?;
        self.rx = rx;
        self.guard = CancelGuard(cancel);
        self.first = Some(Finish {
            reason: f.reason,
            prompt_tokens: f.prompt_tokens,
            completion_tokens: used,
            prefill_s: f.prefill_s,
            decode_s: f.decode_s,
        });
        if let Some(t) = &close {
            self.text.push_str(t);
        }
        Ok(close)
    }

    async fn next(&mut self, chat: &Chat) -> Result<Piece, ApiError> {
        loop {
            match self.rx.recv().await {
                Some(Event::Started {
                    prompt_tokens,
                    cached_tokens,
                }) => {
                    // A continuation's prompt is this request's own plus its output: the usage keeps the first.
                    if self.first.is_none() {
                        self.prompt_tokens = prompt_tokens;
                        self.cached_tokens = cached_tokens;
                    }
                }
                Some(Event::Token { id: t, top }) => {
                    if self.stopped_by_string {
                        continue;
                    }
                    if let Some(c) = &mut self.cont {
                        c.generated.push(t);
                    }
                    if let Some(p) = top
                        && self.logprobs_on
                    {
                        self.logprobs.push(Logprob {
                            id: t,
                            logprob: p.logprob as f64,
                            top: p.top.iter().map(|&(i, l)| (i, l as f64)).collect(),
                        });
                    }
                    let piece = self
                        .dec
                        .push(chat, t)
                        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                    if piece.is_empty() {
                        continue;
                    }
                    let start = self.text.len();
                    self.text.push_str(&piece);
                    for s in &self.stops {
                        let from = start.saturating_sub(s.len());
                        if let Some(i) = self.text[from..].find(s.as_str()) {
                            self.text.truncate(from + i);
                            self.stopped_by_string = true;
                            self.guard.0.store(true, Ordering::Relaxed);
                        }
                    }
                    if self.text.len() > start {
                        return Ok(Piece::Text {
                            text: self.text[start..].to_string(),
                            logprobs: std::mem::take(&mut self.logprobs),
                        });
                    }
                }
                Some(Event::Loading { .. }) => continue,
                Some(Event::Done(mut f)) => {
                    if self.stopped_by_string {
                        f.reason = FinishReason::Stop;
                    }
                    if f.reason == FinishReason::Length
                        && let Some(c) = self.cont.take()
                    {
                        if let Some(text) = self.resume(c, &f)? {
                            return Ok(Piece::Text {
                                text,
                                logprobs: std::mem::take(&mut self.logprobs),
                            });
                        }
                        continue;
                    }
                    self.cont = None;
                    if let Some(a) = self.first.take() {
                        f.prompt_tokens = a.prompt_tokens;
                        f.completion_tokens += a.completion_tokens;
                        f.prefill_s += a.prefill_s;
                        f.decode_s += a.decode_s;
                    }
                    return Ok(Piece::Done {
                        finish: f,
                        logprobs: std::mem::take(&mut self.logprobs),
                    });
                }
                Some(Event::Error(e)) => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e)),
                None => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped".into())),
            }
        }
    }
}

/// Incremental splitter of reasoning / content, holding back partial tags and stopping at tool calls.
struct Splitter {
    dialect: Dialect,
    in_reasoning: bool,
    tools: bool,
    in_tool: bool,
    content_started: bool,
    buf: String,
}

/// One of the three turn formats: the Qwen XML, the message tokens of a family that writes them, or
/// the recipient-addressed channels of the Muse family.
enum StreamSplitter {
    Qwen(Splitter),
    Message(MessageSplitter),
    Channel(ChannelSplitter),
}

impl StreamSplitter {
    fn for_turn(p: &Prepared) -> Self {
        if p.channel {
            StreamSplitter::Channel(ChannelSplitter::new())
        } else if p.msg {
            StreamSplitter::Message(if p.no_think_prefill {
                MessageSplitter::prefilled_text()
            } else {
                MessageSplitter::new()
            })
        } else {
            StreamSplitter::Qwen(Splitter::new(p.dialect, p.thinking, p.tools))
        }
    }

    fn push(&mut self, s: &str, last: bool) -> Vec<Delta> {
        match self {
            StreamSplitter::Qwen(q) => q.push(s, last),
            StreamSplitter::Message(m) => m.push(s, last),
            StreamSplitter::Channel(c) => c.push(s, last),
        }
    }
}

impl Splitter {
    fn new(dialect: Dialect, thinking: bool, tools: bool) -> Self {
        Splitter {
            dialect,
            // A model that opens its own block starts outside it: the tag decides (`push`).
            in_reasoning: thinking && !dialect.opens_thinking(),
            tools,
            in_tool: false,
            content_started: false,
            buf: String::new(),
        }
    }

    fn push(&mut self, s: &str, last: bool) -> Vec<Delta> {
        self.buf.push_str(s);
        let mut out = Vec::new();
        loop {
            if self.in_tool {
                self.buf.clear();
                return out;
            }
            if self.in_reasoning {
                let end = self.dialect.think_end();
                if let Some(i) = self.buf.find(end) {
                    let r = self.buf[..i].to_string();
                    if !r.is_empty() {
                        out.push(Delta::Reasoning(r));
                    }
                    self.buf.drain(..i + end.len());
                    self.in_reasoning = false;
                    continue;
                }
                let keep = if last { 0 } else { holdback(&self.buf, &[end]) };
                let n = self.buf.len() - keep;
                if n > 0 {
                    out.push(Delta::Reasoning(self.buf[..n].to_string()));
                    self.buf.drain(..n);
                }
                return out;
            }
            if !self.content_started {
                let t = self.buf.trim_start().len();
                self.buf.drain(..self.buf.len() - t);
                if self.buf.is_empty() {
                    return out;
                }
                let open = self.dialect.think_open();
                if self.dialect.opens_thinking() {
                    if let Some(rest) = self.buf.strip_prefix(open) {
                        self.buf = rest.to_string();
                        self.in_reasoning = true;
                        continue;
                    }
                    // Not enough of the turn yet to tell the tag from text.
                    if !last && open.starts_with(self.buf.as_str()) {
                        return out;
                    }
                }
                self.content_started = true;
            }
            let starts = self.dialect.tool_starts();
            if self.tools
                && let Some(i) = starts.iter().filter_map(|t| self.buf.find(t)).min()
            {
                let c = self.buf[..i].trim_end().to_string();
                if !c.is_empty() {
                    out.push(Delta::Content(c));
                }
                self.in_tool = true;
                continue;
            }
            let keep = if last || !self.tools {
                0
            } else {
                holdback(&self.buf, starts)
            };
            let n = self.buf.len() - keep;
            if n > 0 {
                out.push(Delta::Content(self.buf[..n].to_string()));
                self.buf.drain(..n);
            }
            return out;
        }
    }
}

/// The turn split in the format the model writes it (see `Prepared::msg`).
fn parse_turn(p: &Prepared, text: &str) -> text::Parsed {
    if p.channel {
        parse_channel_output(text, p.tools, &p.schemas)
    } else if p.msg {
        if p.no_think_prefill {
            parse_message_output_prefilled(text, p.tools)
        } else {
            parse_message_output(text, p.tools)
        }
    } else {
        parse_output_in(p.dialect, text, p.thinking, p.tools, &p.schemas)
    }
}

fn thinking_flag(st: &AppState, body: &Value) -> bool {
    body["chat_template_kwargs"]["enable_thinking"]
        .as_bool()
        .or(body["enable_thinking"].as_bool())
        .unwrap_or(st.cfg.default_thinking)
}

/// The reasoning level the client asked for, as it asked for it: `Chat::render` turns it into one of the levels the
/// model's own template names.
fn effort(body: &Value) -> Option<&str> {
    body["chat_template_kwargs"]["reasoning_effort"]
        .as_str()
        .or(body["reasoning_effort"].as_str())
        .or(body["reasoning"]["effort"].as_str())
}

fn finish_openai(f: &Finish, has_tools: bool) -> &'static str {
    match f.reason {
        _ if has_tools => "tool_calls",
        FinishReason::Length => "length",
        _ => "stop",
    }
}

fn usage_openai(f: &Finish, cached: usize) -> Value {
    json!({
        "prompt_tokens": f.prompt_tokens,
        "completion_tokens": f.completion_tokens,
        "total_tokens": f.prompt_tokens + f.completion_tokens,
        "prompt_tokens_details": { "cached_tokens": cached },
    })
}

fn timings(f: &Finish, cached: usize) -> Value {
    let new = f.prompt_tokens.saturating_sub(cached);
    json!({
        "prompt_n": new,
        "prompt_ms": f.prefill_s * 1e3,
        "prompt_per_second": new as f64 / f.prefill_s.max(1e-9),
        "predicted_n": f.completion_tokens,
        "predicted_ms": f.decode_s * 1e3,
        "predicted_per_second": f.completion_tokens as f64 / f.decode_s.max(1e-9),
    })
}

/// One OpenAI logprobs content entry — `{id, token, bytes, logprob, top_logprobs}` — for the token `id` and its
/// top alternatives. The token texts come from a single-token decode; the `bytes` come from the raw BPE piece
/// (byte-level fragments included), the same reconstruction `bench/quality_api.py` builds from the tokenizer, never
/// from re-encoding the decoded text (a split multi-byte fragment would become U+FFFD).
fn logprob_entry(chat: &Chat, id: u32, logprob: f64, top: &[(u32, f64)]) -> Value {
    let token = chat.decode(&[id]).unwrap_or_default();
    let bytes = chat.token_bytes(id).unwrap_or_default();
    let top: Vec<Value> = top
        .iter()
        .map(|&(tid, l)| {
            let t = chat.decode(&[tid]).unwrap_or_default();
            let b = chat.token_bytes(tid).unwrap_or_default();
            json!({ "id": tid, "token": t, "bytes": b, "logprob": l })
        })
        .collect();
    json!({ "id": id, "token": token, "bytes": bytes, "logprob": logprob, "top_logprobs": top })
}

/// The `content` array of OpenAI logprobs for a list of entries.
fn logprobs_value(chat: &Chat, entries: &[Logprob]) -> Value {
    json!({ "content": entries
        .iter()
        .map(|e| logprob_entry(chat, e.id, e.logprob, &e.top))
        .collect::<Vec<_>>() })
}

/// `choices[i].logprobs`: the content array when the request asked for logprobs, null otherwise.
fn response_logprobs(chat: &Chat, on: bool, entries: &[Logprob]) -> Value {
    if !on {
        return Value::Null;
    }
    logprobs_value(chat, entries)
}

async fn chat_completions(
    State(st): State<Shared>,
    h: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    check_auth(&st, &h)?;
    let r = resolve_model(&st, &body)?;
    let (messages, images) = openai_messages(&body["messages"])?;
    let thinking = thinking_flag(&st, &body);
    let max_tokens = body["max_completion_tokens"].as_u64().or(body["max_tokens"].as_u64());
    let p = prepare(
        &st,
        &r.chat,
        &r.spec,
        &messages,
        images,
        body.get("tools"),
        thinking,
        effort(&body),
        &body,
        max_tokens,
    )?;
    let id = format!("chatcmpl-{}-{}", now(), st.counter.fetch_add(1, Ordering::Relaxed));
    let model = r.spec.id.to_string();
    let mut g = Gen::start(&st, &r, &p)?;
    if body["stream"].as_bool() != Some(true) {
        let mut logprobs: Vec<Logprob> = Vec::new();
        let f = loop {
            match g.next(&r.chat).await? {
                Piece::Text { logprobs: l, .. } => logprobs.extend(l),
                Piece::Done { finish: f, logprobs: l } => {
                    logprobs.extend(l);
                    break f;
                }
            }
        };
        let parsed = parse_turn(&p, &g.text);
        let mut msg = json!({ "role": "assistant", "content": parsed.content });
        if !parsed.reasoning.is_empty() {
            msg["reasoning_content"] = json!(parsed.reasoning);
        }
        if !parsed.tool_calls.is_empty() {
            msg["tool_calls"] = openai_tool_calls(&parsed.tool_calls, &id);
        }
        return Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": now(), "model": model,
            "choices": [{ "index": 0, "message": msg,
                "logprobs": response_logprobs(&r.chat, p.logprobs, &logprobs),
                "finish_reason": finish_openai(&f, !parsed.tool_calls.is_empty()) }],
            "usage": usage_openai(&f, g.cached_tokens),
            "timings": timings(&f, g.cached_tokens),
        }))
        .into_response());
    }
    let include_usage = body["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    let stream = openai_stream(r.chat.clone(), g, p, id, model, include_usage);
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response())
}

/// `/v1/completions`: raw text completion, classic OpenAI schema. `logprobs` is an int here — the number of top
/// alternatives per token (0 = none), same as the classic API — and each generated token is reported with the same
/// `{id, token, bytes, logprob, top_logprobs}` shape the chat endpoint uses, so a single tool scores both endpoints.
async fn completions(State(st): State<Shared>, h: HeaderMap, Json(body): Json<Value>) -> Result<Response, ApiError> {
    check_auth(&st, &h)?;
    let r = resolve_model(&st, &body)?;
    let prompt = match &body["prompt"] {
        Value::String(s) => s.clone(),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
        _ => return Err(bad("prompt must be a string (arrays of prompts are not supported)")),
    };
    let ids = r.chat.encode(&prompt).map_err(|e| bad(format!("{e:#}")))?;
    if ids.len() >= r.spec.ctx {
        return Err(bad(format!(
            "prompt has {} tokens, context is {}",
            ids.len(),
            r.spec.ctx
        )));
    }
    let top_logprobs = body["logprobs"].as_u64().unwrap_or(0).min(20) as usize;
    let max_tokens = (body["max_tokens"].as_u64().unwrap_or(st.cfg.max_tokens_default as u64) as usize)
        .clamp(1, r.spec.ctx - ids.len());
    let p = Prepared {
        ids,
        drafts: vec![],
        images: vec![],
        image_token: None,
        thinking: false,
        tools: false,
        schemas: text::ToolSchemas::default(),
        // A raw completion returns the model's text as it is: no turn to split, and nothing appended after the
        // prompt itself.
        msg: false,
        channel: false,
        dialect: Dialect::Qwen,
        no_think_prefill: false,
        tail: 0,
        max_tokens,
        sampling: sampling_from(&body, false, &r.spec.sampling),
        stops: stops_from(&body),
        logprobs: top_logprobs > 0,
        top_logprobs,
        think_budget: None,
    };
    let id = format!("cmpl-{}-{}", now(), st.counter.fetch_add(1, Ordering::Relaxed));
    let model = r.spec.id.to_string();
    let mut g = Gen::start(&st, &r, &p)?;
    if body["stream"].as_bool() != Some(true) {
        let mut logprobs: Vec<Logprob> = Vec::new();
        let f = loop {
            match g.next(&r.chat).await? {
                Piece::Text { logprobs: l, .. } => logprobs.extend(l),
                Piece::Done { finish: f, logprobs: l } => {
                    logprobs.extend(l);
                    break f;
                }
            }
        };
        return Ok(Json(json!({
            "id": id, "object": "text_completion", "created": now(), "model": model,
            "choices": [{ "index": 0, "text": g.text,
                "logprobs": response_logprobs(&r.chat, p.logprobs, &logprobs),
                "finish_reason": finish_openai(&f, false) }],
            "usage": usage_openai(&f, g.cached_tokens),
            "timings": timings(&f, g.cached_tokens),
        }))
        .into_response());
    }
    let chat = r.chat.clone();
    let stream = async_stream(move |tx| async move {
        let send = |v: Value| tx.send(SseEvent::default().data(v.to_string())).is_ok();
        loop {
            let piece = match g.next(&chat).await {
                Ok(x) => x,
                Err(e) => {
                    let _ = send(json!({ "error": { "message": e.1 } }));
                    return;
                }
            };
            let (text, lps, done) = match piece {
                Piece::Text { text, logprobs } => (text, logprobs, None),
                Piece::Done { finish, logprobs } => (String::new(), logprobs, Some(finish)),
            };
            let v = json!({ "id": id, "object": "text_completion", "created": now(), "model": model,
                "choices": [{ "index": 0, "text": text, "logprobs": response_logprobs(&chat, p.logprobs, &lps),
                    "finish_reason": Value::Null }] });
            if !send(v) {
                return;
            }
            if let Some(f) = done {
                let mut last = json!({ "id": id, "object": "text_completion", "created": now(), "model": model,
                    "choices": [{ "index": 0, "text": "", "logprobs": Value::Null,
                        "finish_reason": finish_openai(&f, false) }] });
                last["timings"] = timings(&f, g.cached_tokens);
                let _ = send(last);
                let _ = send(
                    json!({ "id": id, "object": "text_completion", "created": now(), "model": model,
                    "choices": [], "usage": usage_openai(&f, g.cached_tokens) }),
                );
                let _ = tx.send(SseEvent::default().data("[DONE]"));
                return;
            }
        }
    });
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response())
}

fn openai_stream(
    chat: Arc<Chat>,
    mut g: Gen,
    p: Prepared,
    id: String,
    model: String,
    include_usage: bool,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    async_stream(move |tx| async move {
        let chunk = |delta: Value, logprobs: Value, finish: Value| {
            json!({ "id": id, "object": "chat.completion.chunk", "created": now(), "model": model,
                    "choices": [{ "index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish }] })
        };
        let send = |v: Value| tx.send(SseEvent::default().data(v.to_string())).is_ok();
        let empty_lp = if p.logprobs {
            json!({ "content": [] })
        } else {
            Value::Null
        };
        if !send(chunk(
            json!({ "role": "assistant", "content": "" }),
            empty_lp.clone(),
            Value::Null,
        )) {
            return;
        }
        let mut sp = StreamSplitter::for_turn(&p);
        loop {
            let piece = match g.next(&chat).await {
                Ok(x) => x,
                Err(e) => {
                    let _ = send(json!({ "error": { "message": e.1 } }));
                    return;
                }
            };
            let (deltas, done, lps) = match piece {
                Piece::Text { text, logprobs } => (sp.push(&text, false), None, logprobs),
                Piece::Done { finish, logprobs } => (sp.push("", true), Some(finish), logprobs),
            };
            // The entries of the piece go with its first delta chunk; a piece that produced no delta (all text held
            // back) still delivers them, so nothing is dropped.
            let mut attached = false;
            for d in deltas {
                let v = match d {
                    Delta::Reasoning(r) => json!({ "reasoning_content": r }),
                    Delta::Content(c) => json!({ "content": c }),
                };
                let lp = if p.logprobs && !attached {
                    attached = true;
                    logprobs_value(&chat, &lps)
                } else {
                    Value::Null
                };
                if !send(chunk(v, lp, Value::Null)) {
                    return;
                }
            }
            if p.logprobs
                && !attached
                && !lps.is_empty()
                && !send(chunk(json!({}), logprobs_value(&chat, &lps), Value::Null))
            {
                return;
            }
            if let Some(f) = done {
                let parsed = parse_turn(&p, &g.text);
                if !parsed.tool_calls.is_empty() {
                    let mut calls = openai_tool_calls(&parsed.tool_calls, &id);
                    for (i, c) in calls.as_array_mut().unwrap().iter_mut().enumerate() {
                        c["index"] = json!(i);
                    }
                    let _ = send(chunk(json!({ "tool_calls": calls }), Value::Null, Value::Null));
                }
                let mut last = chunk(
                    json!({}),
                    Value::Null,
                    json!(finish_openai(&f, !parsed.tool_calls.is_empty())),
                );
                last["timings"] = timings(&f, g.cached_tokens);
                let _ = send(last);
                if include_usage {
                    let _ = send(
                        json!({ "id": id, "object": "chat.completion.chunk", "created": now(), "model": model, "choices": [], "usage": usage_openai(&f, g.cached_tokens) }),
                    );
                }
                let _ = tx.send(SseEvent::default().data("[DONE]"));
                return;
            }
        }
    })
}

/// Minimal channel-backed stream: the producer future runs in a task and ends when the client goes away.
fn async_stream<F, Fut>(f: F) -> impl Stream<Item = Result<SseEvent, Infallible>>
where
    F: FnOnce(mpsc::UnboundedSender<SseEvent>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = mpsc::unbounded_channel();
    let task = tokio::spawn(f(tx));
    let abort = AbortOnDrop(task);
    futures_util::stream::unfold((rx, abort), |(mut rx, abort)| async move {
        rx.recv().await.map(|e| (Ok(e), (rx, abort)))
    })
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn anthropic_thinking(st: &AppState, body: &Value) -> bool {
    match body["thinking"]["type"].as_str() {
        Some("enabled") | Some("adaptive") => true,
        Some("disabled") => false,
        _ => st.cfg.default_thinking,
    }
}

fn anthropic_stop(f: &Finish, tools: bool, by_string: bool) -> &'static str {
    match f.reason {
        _ if tools => "tool_use",
        FinishReason::Length => "max_tokens",
        _ if by_string => "stop_sequence",
        _ => "end_turn",
    }
}

async fn anthropic_count_tokens(
    State(st): State<Shared>,
    h: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    let r = resolve_model(&st, &body)?;
    let (messages, images) = anthropic_messages_to_template(&body)?;
    let p = prepare(
        &st,
        &r.chat,
        &r.spec,
        &messages,
        images,
        body.get("tools"),
        anthropic_thinking(&st, &body),
        None,
        &body,
        Some(1),
    )?;
    Ok(Json(json!({ "input_tokens": p.ids.len() })))
}

async fn anthropic_messages(
    State(st): State<Shared>,
    h: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    check_auth(&st, &h)?;
    let r = resolve_model(&st, &body)?;
    let (messages, images) = anthropic_messages_to_template(&body)?;
    let thinking = anthropic_thinking(&st, &body);
    let p = prepare(
        &st,
        &r.chat,
        &r.spec,
        &messages,
        images,
        body.get("tools"),
        thinking,
        effort(&body),
        &body,
        body["max_tokens"].as_u64(),
    )?;
    let id = format!("msg_{}{}", now(), st.counter.fetch_add(1, Ordering::Relaxed));
    let model = r.spec.id.to_string();
    let mut g = Gen::start(&st, &r, &p)?;
    if body["stream"].as_bool() != Some(true) {
        let f = loop {
            match g.next(&r.chat).await? {
                Piece::Text { .. } => {}
                Piece::Done { finish: f, .. } => break f,
            }
        };
        let parsed = parse_turn(&p, &g.text);
        let mut content = Vec::new();
        if !parsed.reasoning.is_empty() {
            content.push(json!({ "type": "thinking", "thinking": parsed.reasoning, "signature": "" }));
        }
        if !parsed.content.is_empty() {
            content.push(json!({ "type": "text", "text": parsed.content }));
        }
        for (i, c) in parsed.tool_calls.iter().enumerate() {
            content.push(
                json!({ "type": "tool_use", "id": format!("toolu_{id}_{i}"), "name": c.name, "input": c.arguments }),
            );
        }
        return Ok(Json(json!({
            "id": id, "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": anthropic_stop(&f, !parsed.tool_calls.is_empty(), g.stopped_by_string), "stop_sequence": null,
            "usage": { "input_tokens": f.prompt_tokens, "output_tokens": f.completion_tokens, "cache_read_input_tokens": g.cached_tokens },
        }))
        .into_response());
    }
    let chat = r.chat.clone();
    let stream = async_stream(move |tx| async move {
        let ev = |name: &str, v: Value| tx.send(SseEvent::default().event(name).data(v.to_string())).is_ok();
        let start = json!({ "type": "message_start", "message": { "id": id, "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": null, "stop_sequence": null, "usage": { "input_tokens": p.ids.len(), "output_tokens": 0 } } });
        if !ev("message_start", start) {
            return;
        }
        let mut sp = StreamSplitter::for_turn(&p);
        let mut idx: i64 = -1;
        let mut cur: Option<&'static str> = None;
        loop {
            let piece = match g.next(&chat).await {
                Ok(x) => x,
                Err(e) => {
                    let _ = ev(
                        "error",
                        json!({ "type": "error", "error": { "type": "api_error", "message": e.1 } }),
                    );
                    return;
                }
            };
            let (deltas, done) = match piece {
                Piece::Text { text: t, .. } => (sp.push(&t, false), None),
                Piece::Done { finish: f, .. } => (sp.push("", true), Some(f)),
            };
            for d in deltas {
                let (kind, delta) = match d {
                    Delta::Reasoning(r) => ("thinking", json!({ "type": "thinking_delta", "thinking": r })),
                    Delta::Content(c) => ("text", json!({ "type": "text_delta", "text": c })),
                };
                if cur != Some(kind) {
                    if cur.is_some() {
                        if kind == "text" {
                            let _ = ev(
                                "content_block_delta",
                                json!({ "type": "content_block_delta", "index": idx, "delta": { "type": "signature_delta", "signature": "" } }),
                            );
                        }
                        let _ = ev(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        );
                    }
                    idx += 1;
                    let block = if kind == "thinking" {
                        json!({ "type": "thinking", "thinking": "", "signature": "" })
                    } else {
                        json!({ "type": "text", "text": "" })
                    };
                    let _ = ev(
                        "content_block_start",
                        json!({ "type": "content_block_start", "index": idx, "content_block": block }),
                    );
                    cur = Some(kind);
                }
                if !ev(
                    "content_block_delta",
                    json!({ "type": "content_block_delta", "index": idx, "delta": delta }),
                ) {
                    return;
                }
            }
            if let Some(f) = done {
                if cur.is_some() {
                    let _ = ev(
                        "content_block_stop",
                        json!({ "type": "content_block_stop", "index": idx }),
                    );
                }
                let parsed = parse_turn(&p, &g.text);
                for (i, c) in parsed.tool_calls.iter().enumerate() {
                    idx += 1;
                    let _ = ev(
                        "content_block_start",
                        json!({ "type": "content_block_start", "index": idx,
                        "content_block": { "type": "tool_use", "id": format!("toolu_{id}_{i}"), "name": c.name, "input": {} } }),
                    );
                    let _ = ev(
                        "content_block_delta",
                        json!({ "type": "content_block_delta", "index": idx,
                        "delta": { "type": "input_json_delta", "partial_json": c.arguments.to_string() } }),
                    );
                    let _ = ev(
                        "content_block_stop",
                        json!({ "type": "content_block_stop", "index": idx }),
                    );
                }
                let _ = ev(
                    "message_delta",
                    json!({ "type": "message_delta",
                    "delta": { "stop_reason": anthropic_stop(&f, !parsed.tool_calls.is_empty(), g.stopped_by_string), "stop_sequence": null },
                    "usage": { "output_tokens": f.completion_tokens } }),
                );
                let _ = ev("message_stop", json!({ "type": "message_stop" }));
                return;
            }
        }
    });
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_budget_reads_both_dialects() {
        assert_eq!(
            reasoning_budget(&json!({ "reasoning": { "max_tokens": 1200 } })),
            Some(1200)
        );
        assert_eq!(
            reasoning_budget(&json!({ "thinking": { "type": "enabled", "budget_tokens": 2048 } })),
            Some(2048)
        );
        assert_eq!(reasoning_budget(&json!({ "reasoning": { "effort": "high" } })), None);
        assert_eq!(reasoning_budget(&json!({})), None);
        // The top-level names of the servers coding agents target (#349).
        for name in ["thinking_token_budget", "thinking_budget", "thinking_budget_tokens"] {
            assert_eq!(reasoning_budget(&json!({ name: 8192 })), Some(8192), "{name}");
        }
        // llama.cpp's -1 is "unlimited": no budget, and the next name is not read instead.
        assert_eq!(reasoning_budget(&json!({ "thinking_budget_tokens": -1 })), None);
        assert_eq!(
            reasoning_budget(&json!({ "thinking_token_budget": -1, "thinking_budget": 100 })),
            None
        );
        // The request's own dialect wins over a top-level field.
        assert_eq!(
            reasoning_budget(&json!({ "reasoning": { "max_tokens": 1200 }, "thinking_budget": 9 })),
            Some(1200)
        );
    }

    #[test]
    fn the_budget_close_ends_the_reasoning_block() {
        for d in [Dialect::Qwen, Dialect::Hy4] {
            let close = budget_close(d);
            assert!(close.trim_end().ends_with(d.think_end()));
            assert_eq!(close.matches(d.think_end()).count(), 1);
        }
    }

    #[test]
    fn splitter_streams_reasoning_then_content() {
        let mut s = Splitter::new(Dialect::Qwen, true, true);
        let mut all = Vec::new();
        for piece in [
            "I think",
            " so</th",
            "ink>\n\nHello",
            " world<tool",
            "_call>\n<function=x>",
        ] {
            all.extend(s.push(piece, false));
        }
        all.extend(s.push("", true));
        let r: String = all
            .iter()
            .filter_map(|d| {
                if let Delta::Reasoning(r) = d {
                    Some(r.as_str())
                } else {
                    None
                }
            })
            .collect();
        let c: String = all
            .iter()
            .filter_map(|d| {
                if let Delta::Content(c) = d {
                    Some(c.as_str())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(r, "I think so");
        assert_eq!(c, "Hello world");
    }

    /// Hy4's tags, fed byte by byte (#354): the reasoning ends at `</think:opensource>` and the text stops at the
    /// calls, whose wrapper never reaches the client as text.
    #[test]
    fn splitter_streams_a_mistral_turn() {
        // The tag arrives in pieces, the reasoning and the text after it; nothing of the tag reaches the client.
        let mut sp = Splitter::new(Dialect::Mistral, true, false);
        let mut got = Vec::new();
        for piece in ["[TH", "INK]", "plan", "[/THINK]", "Pa", "ris."] {
            got.extend(sp.push(piece, false));
        }
        got.extend(sp.push("", true));
        let reasoning: String = got
            .iter()
            .filter_map(|d| {
                if let Delta::Reasoning(r) = d {
                    Some(r.as_str())
                } else {
                    None
                }
            })
            .collect();
        let content: String = got
            .iter()
            .filter_map(|d| {
                if let Delta::Content(c) = d {
                    Some(c.as_str())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!((reasoning.as_str(), content.as_str()), ("plan", "Paris."));
        // A turn that does not open the block is all text.
        let mut sp = Splitter::new(Dialect::Mistral, true, false);
        let mut got = sp.push("Paris.", false);
        got.extend(sp.push("", true));
        assert!(matches!(got.as_slice(), [Delta::Content(c)] if c == "Paris."));
    }

    #[test]
    fn splitter_streams_a_hy4_turn() {
        let out = "17*23 is 391</think:opensource>391.<tool_calls:opensource><tool_call:opensource>bash\
<arg_key:opensource>command</arg_key:opensource><arg_value:opensource>ls</arg_value:opensource>\
</tool_call:opensource></tool_calls:opensource>";
        let mut s = Splitter::new(Dialect::Hy4, true, true);
        let (mut r, mut c) = (String::new(), String::new());
        for (i, ch) in out.char_indices() {
            let last = i + ch.len_utf8() == out.len();
            for d in s.push(&out[i..i + ch.len_utf8()], last) {
                match d {
                    Delta::Reasoning(x) => r.push_str(&x),
                    Delta::Content(x) => c.push_str(&x),
                }
            }
        }
        assert_eq!((r.as_str(), c.as_str()), ("17*23 is 391", "391."));
    }

    #[test]
    fn image_parts_are_extracted() {
        let user = json!([{ "type": "text", "text": "hi" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,aGVsbG8=" } }]);
        let (content, images) = content_parts(&user, "user").unwrap();
        assert!(content.is_array());
        assert_eq!(images, vec![b"hello".to_vec()]);
        assert!(content_parts(&user, "system").is_err());
        assert!(content_parts(&json!({ "type": "image" }), "user").is_err());

        let msgs = json!([{ "role": "user", "content": [
            { "type": "image_url", "image_url": "data:image/png;base64,aGVsbG8=" },
            { "type": "text", "text": "what is this?" }] }]);
        let (converted, images) = openai_messages(&msgs).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(converted[0]["content"][0]["type"], "image_url");
    }

    #[test]
    fn anthropic_image_conversion() {
        let body = json!({ "messages": [{ "role": "user", "content": [
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "aGVsbG8=" } },
            { "type": "text", "text": "what is this?" }] }] });
        let (m, images) = anthropic_messages_to_template(&body).unwrap();
        assert_eq!(images, vec![b"hello".to_vec()]);
        assert_eq!(m[0]["content"][0]["type"], "image");
        assert_eq!(m[0]["content"][1]["type"], "text");
    }

    #[test]
    fn anthropic_conversion() {
        let body = json!({ "system": "be brief", "messages": [
            { "role": "user", "content": "hi" },
            { "role": "assistant", "content": [{ "type": "tool_use", "id": "t1", "name": "ls", "input": { "path": "." } }] },
            { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "t1", "content": "a.txt" }] }
        ]});
        let (m, imgs) = anthropic_messages_to_template(&body).unwrap();
        assert!(imgs.is_empty());
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[2]["tool_calls"][0]["function"]["name"], "ls");
        assert_eq!(m[3]["role"], "tool");
        assert_eq!(m[3]["content"], "a.txt");
    }
}

#[cfg(test)]
mod norm_tests {
    use super::{original_text, unescape};

    #[test]
    fn line_numbers_are_removed() {
        let s = "   1→#include <hip/hip_runtime.h>\n   2→\n  12: let x = 1;\n    5\tif (a) {}\n 7| tail";
        assert_eq!(
            original_text(s),
            "#include <hip/hip_runtime.h>\n\nlet x = 1;\nif (a) {}\ntail"
        );
    }

    #[test]
    fn escapes_are_resolved_before_the_numbers() {
        let s = "  1\\u2192#include <x>\\n  2\\u2192int y;";
        // `\u2192` is the arrow, so the prefix is recognized after the escapes are resolved.
        assert_eq!(original_text(s), "#include <x>\nint y;");
    }

    #[test]
    fn plain_text_and_odd_text_survive() {
        assert_eq!(original_text("ciao\nmondo"), "ciao\nmondo");
        assert_eq!(
            original_text("1234567890 is too long to be a line number"),
            "1234567890 is too long to be a line number"
        );
        assert_eq!(unescape("a\\n\\\"b\\\"\\\\c\\qd"), "a\n\"b\"\\c\\qd");
    }
}

#[cfg(test)]
mod router_tests {
    use super::*;

    fn id(s: &str) -> Arc<str> {
        Arc::from(s)
    }

    /// A loaded model hides the loading state of another one, an entry that is neither is unloaded, and a failure is
    /// reported for the id it happened on only: a broken model must not hide the one that works.
    #[test]
    fn status_reports_one_model_at_a_time() {
        let status = RouterStatus {
            loaded: Some(id("a")),
            loading: Some(id("b")),
            failure: Some((id("c"), "no memory".to_string())),
        };
        assert_eq!(status.value("a"), json!({ "value": "loaded" }));
        assert_eq!(status.value("b"), json!({ "value": "loading" }));
        assert_eq!(status.value("c")["value"], json!("failed"));
        assert_eq!(status.value("c")["message"], json!("no memory"));
        assert_eq!(status.value("d"), json!({ "value": "unloaded" }));
        let idle = RouterStatus {
            loaded: None,
            loading: None,
            failure: None,
        };
        assert_eq!(idle.value("a"), json!({ "value": "unloaded" }));
    }

    /// The frame carries what a watching client reads: the event name, the model and the status, and nothing that
    /// looks like a failure when the load went fine.
    #[test]
    fn frames_carry_a_status_and_a_failure_only_when_there_is_one() {
        let loaded: Value =
            serde_json::from_str(&router_status_frame("a", &status_value(&ModelState::Loaded))).unwrap();
        assert_eq!(loaded["event"], json!("model_status"));
        assert_eq!(loaded["model"], json!("a"));
        assert_eq!(loaded["data"]["status"], json!("loaded"));
        assert!(loaded["data"].get("failed").is_none());
        assert!(loaded["data"].get("message").is_none());

        let failed = router_status_frame("b", &status_value(&ModelState::Failed("no memory".to_string())));
        let failed: Value = serde_json::from_str(&failed).unwrap();
        assert_eq!(failed["data"]["status"], json!("failed"));
        assert_eq!(failed["data"]["failed"], json!(true));
        assert_eq!(failed["data"]["message"], json!("no memory"));
    }
}
