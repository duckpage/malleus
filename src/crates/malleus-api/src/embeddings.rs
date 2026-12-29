//! `POST /v1/embeddings`, the OpenAI schema (#390).

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use base64::Engine as _;
use malleus_embed::{Embedder, normalize};
use serde_json::{Value, json};

use crate::{ApiError, Shared, bad, check_auth, not_found};

/// Inputs of one request, the limit the OpenAI API documents.
const MAX_INPUTS: usize = 2048;
/// Tokens computed before the threads go to the next request: a search does not wait for a whole indexing batch.
const TURN_TOKENS: usize = 4096;

#[derive(Debug, PartialEq)]
enum Input {
    Text(String),
    Tokens(Vec<u32>),
}

/// A string, an array of strings, an array of token ids, or an array of those.
fn inputs(v: &Value) -> Result<Vec<Input>, String> {
    let shape = "`input` must be a string, an array of strings, or arrays of token ids";
    let tokens = |a: &[Value]| -> Result<Input, String> {
        a.iter()
            .map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()))
            .collect::<Option<Vec<_>>>()
            .map(Input::Tokens)
            .ok_or_else(|| shape.to_string())
    };
    let out = match v {
        Value::String(s) => vec![Input::Text(s.clone())],
        Value::Array(a) if a.first().is_some_and(Value::is_number) => vec![tokens(a)?],
        Value::Array(a) => a
            .iter()
            .map(|x| match x {
                Value::String(s) => Ok(Input::Text(s.clone())),
                Value::Array(t) => tokens(t),
                _ => Err(shape.to_string()),
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(shape.into()),
    };
    if out.is_empty() {
        return Err("`input` is empty".into());
    }
    if out.len() > MAX_INPUTS {
        return Err(format!(
            "{} inputs, past the limit of {MAX_INPUTS} a request",
            out.len()
        ));
    }
    Ok(out)
}

/// Splits a request into runs of about `TURN_TOKENS`, at least one input each, in order.
fn turns(mut batch: Vec<Vec<u32>>) -> Vec<Vec<Vec<u32>>> {
    let mut out = Vec::new();
    while !batch.is_empty() {
        let mut total = 0;
        let n = batch
            .iter()
            .take_while(|t| {
                total += t.len();
                total <= TURN_TOKENS
            })
            .count()
            .max(1);
        let rest = batch.split_off(n);
        out.push(std::mem::replace(&mut batch, rest));
    }
    out
}

fn encode(v: &[f32], base64: bool) -> Value {
    if base64 {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        json!(base64::engine::general_purpose::STANDARD.encode(bytes))
    } else {
        json!(v)
    }
}

pub(crate) async fn embeddings(
    State(st): State<Shared>,
    h: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&st, &h)?;
    let e = st
        .embedder
        .clone()
        .ok_or_else(|| bad("this server has no embedding model (MALLEUS_EMBED_MODEL)"))?;
    if let Some(id) = body["model"].as_str().filter(|s| !s.is_empty() && *s != e.id) {
        return Err(if st.catalog.get(id).is_some() {
            bad(format!("`{id}` is a chat model; the embedding model is `{}`", e.id))
        } else {
            not_found(format!(
                "model `{id}` is not available; the embedding model is `{}`",
                e.id
            ))
        });
    }
    let base64 = match &body["encoding_format"] {
        Value::Null => false,
        Value::String(s) if s == "float" => false,
        Value::String(s) if s == "base64" => true,
        _ => return Err(bad("`encoding_format` must be `float` or `base64`")),
    };
    let native = e.dimensions();
    let dims = match &body["dimensions"] {
        Value::Null => native,
        v => v
            .as_u64()
            .map(|d| d as usize)
            .filter(|d| (1..=native).contains(d))
            .ok_or_else(|| bad(format!("`dimensions` must be between 1 and {native}")))?,
    };
    let inputs = inputs(&body["input"]).map_err(bad)?;
    let e2 = e.clone();
    let batch = blocking(move || {
        inputs
            .into_iter()
            .enumerate()
            .map(|(i, x)| {
                match x {
                    Input::Text(s) => e2.tokenize(&s),
                    Input::Tokens(t) => e2.close(t),
                }
                .map_err(|err| bad(format!("input {i}: {err:#}")))
            })
            .collect::<Result<Vec<_>, _>>()
    })
    .await??;
    let tokens: usize = batch.iter().map(Vec::len).sum();
    let mut data = Vec::with_capacity(batch.len());
    for turn in turns(batch) {
        let _turn = st.embed_turn.acquire().await.expect("never closed");
        let e = e.clone();
        let vectors = blocking(move || e.embed(&turn))
            .await?
            .map_err(|err| internal(format!("{err:#}")))?;
        for mut v in vectors {
            if dims < native {
                v.truncate(dims);
                normalize(&mut v);
            }
            data.push(json!({ "object": "embedding", "index": data.len(), "embedding": encode(&v, base64) }));
        }
    }
    Ok(Json(json!({
        "object": "list",
        "data": data,
        "model": e.id,
        "usage": { "prompt_tokens": tokens, "total_tokens": tokens },
    })))
}

fn internal(msg: String) -> ApiError {
    ApiError(StatusCode::INTERNAL_SERVER_ERROR, msg)
}

/// Runs CPU work off the threads that answer HTTP.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| internal(format!("the embedding task failed: {e}")))
}

/// The entry in `/v1/models`: `type` and `dimensions` are what tells it from a chat model.
pub(crate) fn model_json(e: &Embedder) -> Value {
    json!({
        "id": e.id,
        "object": "model",
        "owned_by": "malleus",
        "type": "embedding",
        "context_length": e.ctx,
        "dimensions": e.dimensions(),
    })
}

/// The entry in the router catalog: always loaded, it is not one of the models that take turns on the GPU.
pub(crate) fn router_entry(e: &Embedder) -> Value {
    let mut v = model_json(e);
    v["status"] = json!({ "value": "loaded" });
    v["source"] = json!("preset");
    v["meta"] = json!({ "n_ctx": e.ctx, "n_ctx_train": e.ctx, "n_embd": e.dimensions() });
    v["architecture"] = json!({ "input_modalities": ["text"], "output_modalities": ["embeddings"] });
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_input_shape_is_read() {
        let text = |s: &str| Input::Text(s.into());
        assert_eq!(inputs(&json!("a")).unwrap(), [text("a")]);
        assert_eq!(inputs(&json!(["a", "b"])).unwrap(), [text("a"), text("b")]);
        assert_eq!(inputs(&json!([1, 2])).unwrap(), [Input::Tokens(vec![1, 2])]);
        assert_eq!(
            inputs(&json!([[1], [2, 3]])).unwrap(),
            [Input::Tokens(vec![1]), Input::Tokens(vec![2, 3])]
        );
        for wrong in [
            json!(null),
            json!([]),
            json!(3),
            json!([1, "a"]),
            json!([[-1]]),
            json!([{}]),
        ] {
            assert!(inputs(&wrong).is_err(), "{wrong}");
        }
        assert!(inputs(&json!(vec!["a"; MAX_INPUTS + 1])).is_err());
    }

    #[test]
    fn turns_keep_the_order_and_every_input() {
        let batch: Vec<Vec<u32>> = [10, 5000, 4000, 90, 10].iter().map(|&n| vec![n; n as usize]).collect();
        let t = turns(batch.clone());
        assert_eq!(t.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1, 2, 1]);
        assert_eq!(t.concat(), batch);
    }

    #[test]
    fn base64_is_little_endian_f32() {
        assert_eq!(encode(&[1.0, -2.0], true), json!("AACAPwAAAMA="));
        assert_eq!(encode(&[1.0, -2.0], false), json!([1.0, -2.0]));
    }
}
