#![forbid(unsafe_code)]

use anyhow::{Context, Result, anyhow};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::json;
use std::path::Path;
use tokenizers::Tokenizer;

/// What a request that turns thinking off gets appended after the template's generation prompt, for a family whose
/// template only exposes a reasoning *level* (Inkling-2's `effort_map`): an assistant turn whose reasoning block is
/// already closed, so the first generated token is the text.
///
/// These tokens are not part of the conversation: the next turn renders the assistant message it was given, which
/// for text-only output is `<|message_model|><|content_text|>…` with no empty reasoning segment. Nothing that carries
/// this suffix is therefore a prefix of the next prompt, so the prompt snapshot has to stop in front of it
/// ([`Chat::generation_suffix`]).
pub const NO_THINK_PREFILL: &str =
    "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>";

pub struct Chat {
    tok: Tokenizer,
    env: Environment<'static>,
    template: String,
}

pub struct RenderOptions<'a> {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// Whether the template keeps the reasoning of earlier turns (`preserve_thinking`); None leaves its default.
    pub preserve_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub tools: Option<&'a serde_json::Value>,
}

impl Default for RenderOptions<'_> {
    fn default() -> Self {
        RenderOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            preserve_thinking: None,
            reasoning_effort: None,
            tools: None,
        }
    }
}

/// Hugging Face templates bracket the assistant spans with `{% generation %}` / `{% endgeneration %}`, the markers
/// `return_assistant_tokens_mask` needs. They do not change the rendered text, and minijinja has no such statement,
/// so they become `if true` blocks: the same whitespace control, and the pairing stays balanced.
fn without_generation_markers(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        let Some(end_rel) = rest[start..].find("%}") else { break };
        let end = start + end_rel + 2;
        let tag = &rest[start..end];
        let body = tag
            .trim_start_matches('{')
            .trim_end_matches('}')
            .trim_matches(['%', '-', ' ']);
        out.push_str(&rest[..start]);
        match body {
            "generation" => out.push_str(&tag.replacen("generation", "if true", 1)),
            "endgeneration" | "end generation" => out.push_str(&tag.replacen(body, "endif", 1)),
            _ => out.push_str(tag),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// `tojson` as the reference renders it, Python's `json.dumps(x, ensure_ascii=False, indent=indent,
/// separators=separators, sort_keys=sort_keys)`: keys in the order they were written unless `sort_keys`, `", "` and
/// `": "` between items unless `separators` says otherwise (`","` after an item when indenting), nothing HTML-escaped.
/// That is the text the model was trained on, and the text it writes back in a tool call: rendering a call's
/// arguments any other way makes the next prompt diverge from the tokens it generated, and the cache stop there (#351).
fn py_tojson(value: Value, args: minijinja::value::Kwargs) -> Result<Value, Error> {
    let indent: Option<String> = match args.get::<Option<Value>>("indent")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => match (bool::try_from(v.clone()), v.as_str()) {
            (Ok(true), _) => Some("  ".into()),
            (Ok(false), _) => None,
            (_, Some(s)) => Some(s.to_string()),
            _ => Some(" ".repeat(usize::try_from(v)?)),
        },
    };
    let (item, key) = match args.get::<Option<Value>>("separators")? {
        Some(s) if !s.is_none() => (
            s.get_item(&Value::from(0))?.to_string(),
            s.get_item(&Value::from(1))?.to_string(),
        ),
        _ if indent.is_some() => (",".into(), ": ".into()),
        _ => (", ".into(), ": ".into()),
    };
    let f = PyJson {
        indent,
        item,
        key,
        sort_keys: args.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
        ascii: args.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
    };
    let v = serde_json::to_value(&value)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(e))?;
    let mut out = String::new();
    f.write(&v, 0, &mut out);
    Ok(Value::from_safe_string(out))
}

/// A float as Python's `repr` writes it: the shortest digits that read back, fixed notation for exponents -4..16
/// (`0.0001`, `1e-05`, `1e+16`), `.0` on an integral value.
fn py_float(f: f64) -> String {
    if !f.is_finite() {
        return if f.is_nan() {
            "NaN".into()
        } else if f > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    let sci = format!("{f:e}");
    let (m, e) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = e.parse().unwrap_or(0);
    let (sign, m) = m.strip_prefix('-').map_or(("", m), |m| ("-", m));
    let digits: String = m.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exp) {
        let point = exp + 1;
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        };
        format!("{sign}{body}")
    } else {
        let frac = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        format!(
            "{sign}{}{frac}e{}{:02}",
            &digits[..1],
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

/// The layout of Python's `json.dumps`.
struct PyJson {
    indent: Option<String>,
    item: String,
    key: String,
    sort_keys: bool,
    ascii: bool,
}

impl PyJson {
    fn newline(&self, depth: usize, out: &mut String) {
        if let Some(i) = &self.indent {
            out.push('\n');
            for _ in 0..depth {
                out.push_str(i);
            }
        }
    }

    fn string(&self, s: &str, out: &mut String) {
        let quoted = serde_json::to_string(s).unwrap_or_default();
        if !self.ascii {
            out.push_str(&quoted);
            return;
        }
        for c in quoted.chars() {
            if c.is_ascii() {
                out.push(c);
            } else {
                for u in c.encode_utf16(&mut [0; 2]) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }

    fn write(&self, v: &serde_json::Value, depth: usize, out: &mut String) {
        use serde_json::Value as J;
        match v {
            J::Array(a) if a.is_empty() => out.push_str("[]"),
            J::Object(o) if o.is_empty() => out.push_str("{}"),
            J::Array(a) => {
                out.push('[');
                for (n, x) in a.iter().enumerate() {
                    if n > 0 {
                        out.push_str(&self.item);
                    }
                    self.newline(depth + 1, out);
                    self.write(x, depth + 1, out);
                }
                self.newline(depth, out);
                out.push(']');
            }
            J::Object(o) => {
                let mut kv: Vec<_> = o.iter().collect();
                if self.sort_keys {
                    kv.sort_by(|a, b| a.0.cmp(b.0));
                }
                out.push('{');
                for (n, (k, x)) in kv.into_iter().enumerate() {
                    if n > 0 {
                        out.push_str(&self.item);
                    }
                    self.newline(depth + 1, out);
                    self.string(k, out);
                    out.push_str(&self.key);
                    self.write(x, depth + 1, out);
                }
                self.newline(depth, out);
                out.push('}');
            }
            J::String(s) => self.string(s, out),
            J::Number(n) if n.is_f64() => out.push_str(&py_float(n.as_f64().unwrap_or(0.0))),
            other => out.push_str(&other.to_string()),
        }
    }
}

impl Chat {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tok = std::fs::read(model_dir.join("tokenizer.json")).context("tokenizer.json")?;
        let tpl = std::fs::read_to_string(model_dir.join("chat_template.jinja")).context("chat_template.jinja")?;
        Self::from_parts(&tok, tpl)
    }

    pub fn from_parts(tokenizer_json: &[u8], template: String) -> Result<Self> {
        let tok = Tokenizer::from_bytes(tokenizer_json).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let tpl = without_generation_markers(&template);
        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_filter("tojson", py_tojson);
        env.set_trim_blocks(false);
        env.add_template_owned("chat", tpl)?;
        Ok(Chat { tok, env, template })
    }

    /// The reasoning level to give the template for the one a client asked for. Clients speak one vocabulary
    /// (`minimal`, `low`, `medium`, `high`, ...) and every template accepts its own subset, raising on the rest:
    /// Qwen3.8 takes `xhigh`, `medium`, `low`; Qwen4 takes `xhigh`, `high`, `low`, `off`. The request goes to the
    /// nearest level the template names on the scale below, a tie going to the higher one; a template that names
    /// none of them gets the request as it came.
    pub fn effort_level<'s>(&self, requested: &'s str) -> &'s str {
        const SCALE: [(&str, i32); 9] = [
            ("off", 0),
            ("none", 0),
            ("minimal", 1),
            ("low", 2),
            ("medium", 3),
            ("high", 4),
            ("xhigh", 5),
            ("max", 6),
            ("no_think", 0),
        ];
        let named = |l: &str| self.template.contains(&format!("'{l}'")) || self.template.contains(&format!("\"{l}\""));
        let Some(want) = SCALE.iter().find(|(n, _)| *n == requested).map(|(_, v)| *v) else {
            return requested;
        };
        if named(requested) {
            return requested;
        }
        // `no_think` is Hy4's switch, not a level to land on from another request.
        let best = SCALE
            .iter()
            .filter(|(n, _)| *n != "no_think" && named(n))
            .min_by_key(|(_, v)| ((v - want).abs(), -v));
        best.map_or(requested, |(n, _)| n)
    }

    /// The Jinja template as it was loaded. The API serves it to clients that decide what a model supports from it
    /// (a template with `enable_thinking` takes the reasoning flag, an `image_pad` tokenizer takes images).
    pub fn template(&self) -> &str {
        &self.template
    }

    pub fn render(&self, messages: &serde_json::Value, o: &RenderOptions) -> Result<String> {
        let mut ctx = json!({ "messages": messages, "add_generation_prompt": o.add_generation_prompt });
        if let Some(t) = o.enable_thinking {
            ctx["enable_thinking"] = json!(t);
        }
        if let Some(p) = o.preserve_thinking {
            ctx["preserve_thinking"] = json!(p);
        }
        if let Some(r) = o.reasoning_effort {
            ctx["reasoning_effort"] = json!(self.effort_level(r));
        } else if o.enable_thinking == Some(false) && self.template.contains("'no_think'") {
            // A template that switches reasoning off through `reasoning_effort == 'no_think'` (Hy4) ignores
            // `enable_thinking`: the same request has to reach it as that effort.
            ctx["reasoning_effort"] = json!("no_think");
        } else if o.enable_thinking == Some(false) && self.template.contains("effort_map") {
            // A template that takes the reasoning flag as a level (`effort_map`, Inkling-2) ignores `enable_thinking`
            // too, and its lowest level is the one that turns the block off; the pre-fill that makes a level into a
            // switch is `generation_suffix`'s.
            ctx["reasoning_effort"] = json!("none");
        }
        if let Some(t) = o.tools {
            ctx["tools"] = t.clone();
        }
        let mut out = self.env.get_template("chat")?.render(Value::from_serialize(&ctx))?;
        out.push_str(self.generation_suffix(o));
        Ok(out)
    }

    /// The tokens [`Self::render`] appends after the template's own text: [`NO_THINK_PREFILL`] for a request that
    /// turns thinking off on a template that only takes the flag as a level (`effort_map`, Inkling-2), nothing
    /// otherwise.
    ///
    /// A level of 0 is a hint and not a switch — measured on Inkling-2 it still writes ~65 words of reasoning before
    /// the text, which for a request whose budget is proportional to its input is the whole budget — so the turn is
    /// pre-filled with an empty reasoning block and the first generated token is the text.
    ///
    /// These are the only tokens a prompt carries that the next turn of the same conversation does not reproduce: the
    /// caller cuts them off the prompt snapshot, because a state that ends inside them can never be restored.
    pub fn generation_suffix(&self, o: &RenderOptions) -> &'static str {
        let no_think_level = o.add_generation_prompt
            && o.reasoning_effort.is_none()
            && o.enable_thinking == Some(false)
            && !self.template.contains("'no_think'")
            && self.template.contains("effort_map");
        if no_think_level { NO_THINK_PREFILL } else { "" }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tok
            .encode(text, false)
            .map_err(|e| anyhow!("encode: {e}"))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tok.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))
    }

    /// Whether the model writes its turns in message tokens (`<|content_thinking|>`, `<|content_text|>`,
    /// `<|content_invoke_tool_json|>`) instead of a `thinking` block and XML tool calls: the tokenizer is where the
    /// format is visible, and the API splits the output the way the model writes it.
    pub fn has_message_tokens(&self) -> bool {
        [
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_invoke_tool_json|>",
        ]
        .iter()
        .all(|t| self.token_id(t).is_some())
    }

    /// Whether the model writes its turns in recipient-addressed channels (`<|start|>assistant to=…<|message|>`,
    /// `<|eom|>`, `<|eot|>`; Muse Glimmer). No production model other than a channel family carries all four as
    /// special tokens, and the message-token check above runs first, so the two formats cannot be confused.
    pub fn has_channel_tokens(&self) -> bool {
        !self.has_message_tokens()
            && ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
                .iter()
                .all(|t| self.token_id(t).is_some())
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.tok.token_to_id(s)
    }

    /// The bytes a token id stands for. Byte-level BPE spells each raw byte as one character of the GPT-2 alphabet,
    /// so the raw piece is mapped back through that alphabet; a piece that uses a character outside it (an added
    /// token, or a non-byte-level vocabulary) is taken literally, as UTF-8. This is the same reconstruction
    /// `bench/quality_api.py` builds from the tokenizer, so the engine and the reference tool compare the same bytes.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let piece = self.tok.id_to_token(id)?;
        Some(piece_to_bytes(&piece))
    }

    /// Ids of the tokens whose text carries at least one ASCII or Latin-1/Extended character. The draft head can
    /// then be a subset of `lm_head` (MALLEUS_DRAFT_VOCAB_FILE): punctuation, digits and Latin letters stay,
    /// pure CJK/Cyrillic/Arabic tokens leave. Sorted by id, as the loader expects.
    pub fn latin_vocab_ids(&self) -> Vec<u32> {
        let n = self.tok.get_vocab_size(true);
        let mut out = Vec::with_capacity(n);
        for id in 0..n as u32 {
            // Decode rather than read the raw token: byte-level BPE stores CJK as Latin-1 byte fragments, and
            // those would all pass a check on the raw string.
            if let Ok(s) = self.tok.decode(&[id], false)
                && s.chars()
                    .any(|c| c.is_ascii() || ('\u{00A0}'..='\u{024F}').contains(&c))
            {
                out.push(id);
            }
        }
        out
    }
}

/// The byte a GPT-2 byte-level character stands for — the inverse of the alphabet `bench/quality_api.py` builds
/// ("!".."~", "\xA1".."\xAC", "\xAE".."\xFF", and the remaining control bytes after `U+0100`).
fn byte_of(c: char) -> Option<u8> {
    let u = c as u32;
    match u {
        0x21..=0x7E => Some(u as u8),
        0xA1..=0xAC => Some(u as u8),
        0xAE..=0xFF => Some(u as u8),
        0x100..=0x120 => Some((u - 0x100) as u8),
        0x121 => Some(0x7F),
        0x122..=0x142 => Some((u - 0x122) as u8 + 0x80),
        0x143 => Some(0xAD),
        _ => None,
    }
}

/// Rebuilds the bytes of a raw BPE piece: every character goes through the byte-level alphabet, and the whole piece
/// is taken literally (its UTF-8 bytes) as soon as one of them does not — added tokens and non-byte-level vocabularies.
fn piece_to_bytes(piece: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    for c in piece.chars() {
        match byte_of(c) {
            Some(b) => out.push(b),
            None => return piece.as_bytes().to_vec(),
        }
    }
    out
}

/// Incremental detokenizer that only emits text once it is valid UTF-8.
pub struct StreamDecoder {
    ids: Vec<u32>,
    emitted: usize,
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamDecoder {
    pub fn new() -> Self {
        StreamDecoder {
            ids: Vec::new(),
            emitted: 0,
        }
    }

    pub fn push(&mut self, chat: &Chat, id: u32) -> Result<String> {
        self.ids.push(id);
        let text = chat.decode(&self.ids)?;
        if text.ends_with('\u{FFFD}') || text.len() < self.emitted {
            return Ok(String::new());
        }
        let out = text[self.emitted..].to_string();
        self.emitted = text.len();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPT-2 byte alphabet spells bytes missing from the printable ranges as `U+0100 + index` in the ascending
    /// missing list (0x00..0x20, 0x7F, 0x80..0xA0, 0xAD). Every byte must round-trip.
    fn missing_index(b: u8) -> u8 {
        match b {
            0x00..=0x20 => b,
            0x7F => 0x21,
            0x80..=0xA0 => b - 0x5E,
            0xAD => 0x43,
            _ => panic!("byte {b:#04x} is printable"),
        }
    }

    #[test]
    fn byte_alphabet_round_trips_every_byte() {
        for b in 0u16..=255 {
            let c = match b {
                0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => char::from_u32(b as u32).unwrap(),
                _ => char::from_u32(0x100 + missing_index(b as u8) as u32).unwrap(),
            };
            assert_eq!(byte_of(c), Some(b as u8), "byte {b:#04x}");
        }
    }

    fn tpl(t: &str) -> Chat {
        Chat::from_parts(
            br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#,
            t.to_string(),
        )
        .unwrap()
    }

    /// `tojson` writes what Python's `json.dumps` writes with the same arguments (the reference's filter): the
    /// expected strings are Python's output.
    #[test]
    fn tojson_writes_what_python_writes() {
        let c = tpl("{{ messages|tojson(indent=2) }}");
        let msgs = serde_json::json!([{ "a": [1, { "b": 2 }], "c": {} }]);
        assert_eq!(
            c.render(&msgs, &RenderOptions::default()).unwrap(),
            "[\n  {\n    \"a\": [\n      1,\n      {\n        \"b\": 2\n      }\n    ],\n    \"c\": {}\n  }\n]"
        );
        let c = tpl("{{ messages|tojson(ensure_ascii=true) }}");
        let msgs = serde_json::json!([1e-05, 1e16, 0.5, 123.456, 1e15, -2.5e-7, 100.0, "è😀", "\u{1}\t"]);
        assert_eq!(
            c.render(&msgs, &RenderOptions::default()).unwrap(),
            r#"[1e-05, 1e+16, 0.5, 123.456, 1000000000000000.0, -2.5e-07, 100.0, "\u00e8\ud83d\ude00", "\u0001\t"]"#
        );
    }

    /// A tool call sent back renders as the model wrote it: parameters and keys in its order, Python's spacing.
    /// Anything else makes the next prompt diverge from the generated tokens and the prompt cache stop there (#351).
    #[test]
    fn a_tool_call_renders_as_the_model_wrote_it() {
        let c = tpl(concat!(
            "{% for m in messages %}{% for tc in m.tool_calls %}{{ '<function=' ~ tc.function.name ~ '>\\n' }}",
            "{% for k, v in tc.function.arguments|items %}{{ '<parameter=' ~ k ~ '>\\n' }}",
            "{{ v if v is string else v|tojson }}{{ '\\n</parameter>\\n' }}{% endfor %}{% endfor %}{% endfor %}"
        ));
        let written = "<function=edit>\n<parameter=path>\na.ts\n</parameter>\n<parameter=edits>\n\
                       [{\"oldText\": \"x\", \"newText\": \"y\"}]\n</parameter>\n";
        let args: serde_json::Value =
            serde_json::from_str(r#"{"path": "a.ts", "edits": [{"oldText": "x", "newText": "y"}]}"#).unwrap();
        let msgs = serde_json::json!([{ "role": "assistant", "tool_calls": [
            { "function": { "name": "edit", "arguments": args } }
        ] }]);
        assert_eq!(c.render(&msgs, &RenderOptions::default()).unwrap(), written);
    }

    /// The keyword arguments Hugging Face templates pass to `tojson` must not be refused, and a template that asks
    /// for the compact sorted form gets it.
    #[test]
    fn tojson_takes_python_keyword_arguments() {
        let c = Chat::from_parts(
            br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#,
            r#"{{ tools|tojson(sort_keys=true, separators=(",", ":")) }}|{{ tools|tojson }}"#.to_string(),
        )
        .unwrap();
        let tools = serde_json::json!([{ "type": "function", "function": { "name": "get_weather" } }]);
        let out = c
            .render(
                &serde_json::json!([]),
                &RenderOptions {
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            out,
            r#"[{"function":{"name":"get_weather"},"type":"function"}]|[{"type": "function", "function": {"name": "get_weather"}}]"#
        );
    }

    /// A template that takes the reasoning flag as a level ignores `enable_thinking`: the flag has to reach it as the
    /// lowest level, or a client cannot turn the block off.
    #[test]
    fn enable_thinking_false_is_the_lowest_effort_level() {
        let c = Chat::from_parts(
            br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#,
            r#"{%- set effort_map = {"none": 0.0, "high": 0.9} -%}{{ reasoning_effort|default("0.9") }}"#.to_string(),
        )
        .unwrap();
        let render = |t: Option<bool>| {
            c.render(
                &serde_json::json!([]),
                &RenderOptions {
                    enable_thinking: t,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        // Thinking off reaches the template as the lowest level *and* closes the block with the pre-fill; the level
        // alone is a hint (see `generation_suffix`). Thinking on and the absent flag leave the turn to the model.
        assert_eq!(render(Some(false)), format!("none{NO_THINK_PREFILL}"));
        assert_eq!(render(Some(true)), "0.9");
        assert_eq!(render(None), "0.9");
    }

    /// A client's reasoning level reaches the template as the nearest level that template accepts, ties going up:
    /// Qwen3.8's vocabulary maps as the API always mapped it, Qwen4's no longer receives `medium` (which it rejects)
    /// nor turns `high` into `xhigh`.
    #[test]
    fn reasoning_effort_goes_to_the_nearest_level_the_template_names() {
        let body = br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#;
        let chat = |t: &str| Chat::from_parts(body, t.to_string()).unwrap();
        let qwen38 = chat("{%- if e not in ('xhigh', 'medium', 'low') %}{{ raise_exception('x') }}{%- endif %}");
        let qwen4 = chat("{%- if e not in ('xhigh', 'high', 'low', 'off') %}{{ raise_exception('x') }}{%- endif %}");
        let plain = chat("{{ messages }}");
        for (req, q38, q4) in [
            ("minimal", "low", "low"),
            ("low", "low", "low"),
            ("medium", "medium", "high"),
            ("high", "xhigh", "high"),
            ("xhigh", "xhigh", "xhigh"),
            ("max", "xhigh", "xhigh"),
            ("none", "low", "off"),
            ("off", "low", "off"),
        ] {
            assert_eq!(qwen38.effort_level(req), q38, "qwen3.8 {req}");
            assert_eq!(qwen4.effort_level(req), q4, "qwen4 {req}");
            assert_eq!(plain.effort_level(req), req, "no levels {req}");
        }
        // A level outside the scale is passed through for the template to judge.
        assert_eq!(qwen4.effort_level("turbo"), "turbo");
    }

    /// The tokens the renderer appends after the template's own text are the ones the next turn does not reproduce,
    /// so the caller has to see them: `generation_suffix` names the condition `render` appends by.
    #[test]
    fn the_no_think_pre_fill_is_part_of_the_rendered_turn() {
        let body = br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#;
        let level = Chat::from_parts(
            body,
            r#"{%- set effort_map = {"none": 0.0, "high": 0.9} -%}turn"#.to_string(),
        )
        .unwrap();
        let opts = |t: Option<bool>, e: Option<&'static str>, prompt: bool| RenderOptions {
            add_generation_prompt: prompt,
            enable_thinking: t,
            preserve_thinking: None,
            reasoning_effort: e,
            tools: None,
        };
        // Thinking off, no explicit effort, a template that only takes the flag as a level: the block is closed here.
        let ask = opts(Some(false), None, true);
        assert_eq!(level.generation_suffix(&ask), NO_THINK_PREFILL);
        assert!(
            level
                .render(&serde_json::json!([]), &ask)
                .unwrap()
                .ends_with(NO_THINK_PREFILL)
        );
        // An explicit effort wins: the level the client asked for is the one the template writes.
        assert_eq!(level.generation_suffix(&opts(Some(false), Some("low"), true)), "");
        // Thinking on: the model writes the block itself, and nothing is appended.
        assert_eq!(level.generation_suffix(&opts(Some(true), None, true)), "");
        // No generation prompt (a scoring or continuation call): there is no turn to close.
        assert_eq!(level.generation_suffix(&opts(Some(false), None, false)), "");
        // A template that switches reasoning off itself (the `'no_think'` effort of the Hy4 family) needs no
        // pre-fill: the block is off where the template says so.
        let own = Chat::from_parts(
            body,
            r#"{%- set effort_map = {"none": 0.0} -%}{%- if reasoning_effort == 'no_think' -%}off{%- endif -%}"#
                .to_string(),
        )
        .unwrap();
        assert_eq!(own.generation_suffix(&ask), "");
    }

    #[test]
    fn pieces_are_rebuilt_as_bytes() {
        // "Ġ" is the space byte, "Ċ" the newline byte, "é" (Latin-1) the raw 0xE9 byte;
        // a piece with a character outside the byte alphabet is taken literally.
        assert_eq!(piece_to_bytes("ĠHello"), b" Hello".to_vec());
        assert_eq!(piece_to_bytes("Ċ"), b"\n".to_vec());
        assert_eq!(piece_to_bytes("<|im_start|>"), b"<|im_start|>".to_vec());
        assert_eq!(piece_to_bytes("é"), vec![0xE9]);
        assert_eq!(piece_to_bytes("♥a"), "♥a".as_bytes());
    }
}
