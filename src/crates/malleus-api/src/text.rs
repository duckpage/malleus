//! Splits model output into reasoning, content and tool calls: the `thinking`/`<tool_call>` XML of the Qwen family
//! (and its Hy4 dialect), and the message tokens of the families whose template writes them (Inkling-2).

use serde_json::{Value, json};
use std::collections::HashMap;

pub const THINK_END: &str = "</think>";
pub const TOOL_START: &str = "<tool_call>";

/// Hy4's tags: the same shape as Qwen's, suffixed `:opensource`, with the arguments as key/value pairs (#354).
pub const HY_THINK_OPEN: &str = "<think:opensource>";
pub const HY_THINK_END: &str = "</think:opensource>";
const HY_CALLS_START: &str = "<tool_calls:opensource>";
const HY_CALLS_END: &str = "</tool_calls:opensource>";
const HY_CALL_START: &str = "<tool_call:opensource>";
const HY_CALL_END: &str = "</tool_call:opensource>";
const HY_KEY_START: &str = "<arg_key:opensource>";
const HY_KEY_END: &str = "</arg_key:opensource>";
const HY_VALUE_START: &str = "<arg_value:opensource>";
const HY_VALUE_END: &str = "</arg_value:opensource>";

/// The tags a model of the XML family writes its turn with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Dialect {
    #[default]
    Qwen,
    Hy4,
}

impl Dialect {
    pub fn think_open(self) -> &'static str {
        match self {
            Dialect::Qwen => "<think>",
            Dialect::Hy4 => HY_THINK_OPEN,
        }
    }

    pub fn think_end(self) -> &'static str {
        match self {
            Dialect::Qwen => THINK_END,
            Dialect::Hy4 => HY_THINK_END,
        }
    }

    /// The tags that open the calls. Hy4 wraps them in `<tool_calls:opensource>`; a bare call is read too.
    pub fn tool_starts(self) -> &'static [&'static str] {
        match self {
            Dialect::Qwen => &[TOOL_START],
            Dialect::Hy4 => &[HY_CALLS_START, HY_CALL_START],
        }
    }
}

/// The message-token format: an assistant turn is one or more segments, each opened by a role token and a content
/// token and closed by `<|end_message|>`. Thinking, text and a tool call are three segments, so the same turn can
/// carry both a reasoning block and a call.
pub const MSG_MODEL: &str = "<|message_model|>";
pub const MSG_THINK: &str = "<|content_thinking|>";
pub const MSG_TEXT: &str = "<|content_text|>";
pub const MSG_TOOL: &str = "<|content_invoke_tool_json|>";
pub const MSG_END: &str = "<|end_message|>";
pub const MSG_EOS: &str = "<|content_model_end_sampling|>";

const MSG_MARKERS: &[&str] = &[MSG_MODEL, MSG_THINK, MSG_TEXT, MSG_TOOL, MSG_END, MSG_EOS];

/// The segment a message token opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seg {
    None,
    /// After `<|message_model|>`: the segment's name, which is a tool's name when `<|content_invoke_tool_json|>`
    /// comes next and empty otherwise.
    Name,
    Think,
    Text,
    Tool,
    /// The turn ended (`<|content_model_end_sampling|>`): nothing more is read.
    Done,
}

fn segment(seg: Seg) -> Option<Seg> {
    match seg {
        Seg::Name => None,
        s => Some(s),
    }
}

/// The first message marker in `s`, with its position.
fn next_marker(s: &str) -> Option<(usize, &'static str)> {
    MSG_MARKERS
        .iter()
        .filter_map(|m| s.find(m).map(|i| (i, *m)))
        .min_by_key(|(i, _)| *i)
}

/// `{"name": ..., "args": {...}}` as a tool call. Anything else is not a call and is kept as text.
fn push_tool(p: &mut Parsed, name: &str, json_text: &str) -> bool {
    let Ok(v) = serde_json::from_str::<Value>(json_text) else {
        return false;
    };
    let Some(found) = v["name"].as_str().or_else(|| Some(name).filter(|n| !n.is_empty())) else {
        return false;
    };
    // The template writes the arguments twice (a `name` field and `args`); `args` is the one an OpenAI client reads.
    let arguments = if v.get("args").is_some() {
        v["args"].clone()
    } else {
        v.clone()
    };
    p.tool_calls.push(ToolCall {
        name: found.to_string(),
        arguments,
    });
    true
}

/// The output of a family whose template writes message tokens (Inkling-2): every segment of the assistant turn
/// becomes reasoning, text or a tool call.
pub fn parse_message_output(out: &str, tools: bool) -> Parsed {
    parse_message_output_from(out, tools, Seg::None)
}

/// The same for a turn whose reasoning block was pre-filled closed by the request (`enable_thinking: false`, see
/// `malleus_chat::Chat::render`): the model starts writing the text with no segment token of its own, so the parser
/// starts inside the text segment instead of dropping what comes before the first marker.
pub fn parse_message_output_prefilled(out: &str, tools: bool) -> Parsed {
    parse_message_output_from(out, tools, Seg::Text)
}

fn parse_message_output_from(out: &str, tools: bool, start: Seg) -> Parsed {
    let mut p = Parsed::default();
    let mut seg = start;
    let mut name = String::new();
    let mut call = String::new();
    let mut rest = out;
    while let Some((i, m)) = next_marker(rest) {
        let text = &rest[..i];
        match seg {
            Seg::Think => p.reasoning.push_str(text),
            Seg::Text => p.content.push_str(text),
            Seg::Name => name.push_str(text),
            Seg::Tool => call.push_str(text),
            Seg::None | Seg::Done => {}
        }
        rest = &rest[i + m.len()..];
        match m {
            MSG_MODEL => seg = Seg::Name,
            MSG_THINK => seg = Seg::Think,
            MSG_TEXT => seg = Seg::Text,
            MSG_TOOL => seg = Seg::Tool,
            MSG_END => {
                // The arguments are the only segment whose content is not text: a call the client did not declare is
                // kept as text rather than dropped.
                if seg == Seg::Tool && !(tools && push_tool(&mut p, &name, &call)) {
                    p.content.push_str(&name);
                    p.content.push_str(&call);
                }
                seg = Seg::None;
                name.clear();
                call.clear();
            }
            _ => {
                seg = Seg::Done;
                break;
            }
        }
    }
    match seg {
        Seg::Think => p.reasoning.push_str(rest),
        Seg::Text => p.content.push_str(rest),
        Seg::Name => name.push_str(rest),
        Seg::Tool => {
            if !(tools && push_tool(&mut p, &name, rest)) {
                p.content.push_str(&name);
                p.content.push_str(rest);
            }
        }
        Seg::None | Seg::Done => {}
    }
    p.reasoning = p.reasoning.trim().to_string();
    p.content = p.content.trim().to_string();
    p
}

/// [`parse_message_output`], incrementally: the segments that are text become deltas as they arrive, and the tool
/// calls are read off the whole output once the turn ends (`parse_message_output`), so they are not emitted here.
pub struct MessageSplitter {
    seg: Seg,
    buf: String,
}

impl Default for MessageSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl MessageSplitter {
    pub fn new() -> Self {
        MessageSplitter {
            seg: Seg::None,
            buf: String::new(),
        }
    }

    /// A turn whose reasoning block was pre-filled closed by the request: the deltas that arrive before any marker are
    /// content, not something to drop.
    pub fn prefilled_text() -> Self {
        MessageSplitter {
            seg: Seg::Text,
            buf: String::new(),
        }
    }

    fn emit(&self, out: &mut Vec<Delta>, text: &str) {
        if text.is_empty() {
            return;
        }
        match segment(self.seg) {
            Some(Seg::Think) => out.push(Delta::Reasoning(text.to_string())),
            Some(Seg::Text) => out.push(Delta::Content(text.to_string())),
            _ => {}
        }
    }

    pub fn push(&mut self, s: &str, last: bool) -> Vec<Delta> {
        self.buf.push_str(s);
        let mut out = Vec::new();
        loop {
            if self.seg == Seg::Done {
                self.buf.clear();
                return out;
            }
            let Some((i, m)) = next_marker(&self.buf) else {
                let keep = if last { 0 } else { holdback(&self.buf, MSG_MARKERS) };
                let n = self.buf.len() - keep;
                if n > 0 {
                    let text = self.buf[..n].to_string();
                    self.buf.drain(..n);
                    self.emit(&mut out, &text);
                }
                return out;
            };
            let text = self.buf[..i].to_string();
            self.buf.drain(..i + m.len());
            self.emit(&mut out, &text);
            self.seg = match m {
                MSG_MODEL => Seg::Name,
                MSG_THINK => Seg::Think,
                MSG_TEXT => Seg::Text,
                MSG_TOOL => Seg::Tool,
                MSG_END => Seg::None,
                _ => Seg::Done,
            };
            // The name of a tool and its JSON are dropped here: they are read from the whole output at the end.
            if self.seg == Seg::Name || self.seg == Seg::Tool {
                self.buf.clear();
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

/// One piece of a streamed answer: reasoning goes to `reasoning_content`, text to `content`.
#[derive(Debug)]
pub enum Delta {
    Reasoning(String),
    Content(String),
}

/// The channel format (Muse Glimmer): an assistant turn is one or more segments, each opened by
/// `<|start|>assistant to=RECIPIENT<|message|>` and closed by `<|eom|>` (turn continues) or `<|eot|>`
/// (turn ends). `self` is private reasoning, `user`/`commentary` are text, and any other recipient is
/// a tool call written as atem XML (`<atem:invoke name=…><atem:parameter …>`). The prompt ends with
/// `<|start|>assistant`, so the output starts inside the first segment's header.
pub const CH_START: &str = "<|start|>";
pub const CH_MSG: &str = "<|message|>";
pub const CH_EOM: &str = "<|eom|>";
pub const CH_EOT: &str = "<|eot|>";

const CH_MARKERS: &[&str] = &[CH_START, CH_MSG, CH_EOM, CH_EOT];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChKind {
    Think,
    Text,
    Tool,
}

fn ch_kind(recipient: &str) -> ChKind {
    match recipient.trim() {
        "self" => ChKind::Think,
        "user" | "commentary" => ChKind::Text,
        _ => ChKind::Tool,
    }
}

/// The recipient a segment header names: `…to=NAME` between `<|start|>assistant` and `<|message|>`.
fn ch_recipient(header: &str) -> String {
    let h = header.trim().trim_start_matches(CH_START).trim();
    let h = h.strip_prefix("assistant").unwrap_or(h).trim();
    h.strip_prefix("to=")
        .unwrap_or(h)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string()
}

/// One segment's atem body as a call. A call the client did not declare is kept as text rather than
/// dropped, as in the message-token parser.
fn push_atem(p: &mut Parsed, tools: bool, schemas: &ToolSchemas, body: &str) {
    if !tools {
        p.content.push_str(body);
        return;
    }
    let Some(i) = body.find("<atem:invoke name=\"") else {
        return;
    };
    let rest = &body[i + "<atem:invoke name=\"".len()..];
    let Some((name, rest)) = rest.split_once("\">") else {
        return;
    };
    let end = rest.find("</atem:invoke>").unwrap_or(rest.len());
    let mut args = serde_json::Map::new();
    let mut q = &rest[..end];
    while let Some((_k, krest)) = q.split_once("<atem:parameter name=\"") {
        let Some((key, vrest)) = krest.split_once("\">") else {
            break;
        };
        let Some((v, next)) = vrest.split_once("</atem:parameter>") else {
            break;
        };
        args.insert(key.to_string(), schemas.value(name, key, v));
        q = next;
    }
    p.tool_calls.push(ToolCall {
        name: name.to_string(),
        arguments: Value::Object(args),
    });
}

/// The output of a channel family (Muse Glimmer): every segment becomes reasoning, text or a call.
pub fn parse_channel_output(out: &str, tools: bool, schemas: &ToolSchemas) -> Parsed {
    let mut p = Parsed::default();
    for seg in out.split(CH_START) {
        let Some((header, body)) = seg.split_once(CH_MSG) else {
            continue;
        };
        let body = body.split(CH_EOM).next().unwrap_or(body);
        let body = body.split(CH_EOT).next().unwrap_or(body);
        match ch_kind(&ch_recipient(header)) {
            ChKind::Think => p.reasoning.push_str(body),
            ChKind::Text => {
                if !p.content.is_empty() {
                    p.content.push('\n');
                }
                p.content.push_str(body);
            }
            ChKind::Tool => push_atem(&mut p, tools, schemas, body.trim()),
        }
    }
    p.reasoning = p.reasoning.trim().to_string();
    p.content = p.content.trim().to_string();
    p
}

/// [`parse_channel_output`], incrementally: segment bodies become deltas as they arrive. A tool
/// segment's text is not emitted — the calls are read off the whole output when the turn ends.
pub struct ChannelSplitter {
    /// The text that arrived is a segment header (`to=…`) until the first `<|message|>` of the
    /// segment; after an `<|eom|>`/`<|start|>` it is one again.
    header: bool,
    kind: ChKind,
    done: bool,
    buf: String,
}

impl Default for ChannelSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelSplitter {
    pub fn new() -> Self {
        ChannelSplitter {
            header: true,
            kind: ChKind::Think,
            done: false,
            buf: String::new(),
        }
    }

    fn emit(&self, out: &mut Vec<Delta>, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            ChKind::Think => out.push(Delta::Reasoning(text.to_string())),
            ChKind::Text => out.push(Delta::Content(text.to_string())),
            ChKind::Tool => {}
        }
    }

    pub fn push(&mut self, s: &str, last: bool) -> Vec<Delta> {
        self.buf.push_str(s);
        let mut out = Vec::new();
        loop {
            if self.done {
                self.buf.clear();
                return out;
            }
            if self.header {
                let Some(i) = self.buf.find(CH_MSG) else {
                    // Headers are short (`assistant to=NAME`); hold the whole thing until the marker
                    // completes — draining here would discard the recipient when a header splits.
                    return out;
                };
                let header = self.buf[..i].to_string();
                self.buf.drain(..i + CH_MSG.len());
                self.kind = ch_kind(&ch_recipient(&header));
                self.header = false;
                continue;
            }
            let end = [CH_EOM, CH_EOT, CH_START].iter().filter_map(|m| self.buf.find(m)).min();
            let Some(i) = end else {
                let keep = if last { 0 } else { holdback(&self.buf, CH_MARKERS) };
                let n = self.buf.len() - keep;
                if n > 0 {
                    let text = self.buf[..n].to_string();
                    self.buf.drain(..n);
                    self.emit(&mut out, &text);
                }
                return out;
            };
            let which = [CH_EOM, CH_EOT, CH_START]
                .iter()
                .find(|m| self.buf[i..].starts_with(**m))
                .copied()
                .unwrap();
            let text = self.buf[..i].to_string();
            self.buf.drain(..i + which.len());
            self.emit(&mut out, &text);
            match which {
                CH_EOT => {
                    self.done = true;
                    self.buf.clear();
                    return out;
                }
                _ => self.header = true,
            }
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Parsed {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

fn parse_value(v: &str) -> Value {
    serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.to_string()))
}

/// The declared type of every parameter of the request's tools, by function and parameter name. The XML tool call
/// writes every value as text, so the type is what says whether `{"a": 1}` is an object or the text of a JSON file:
/// a `string` parameter keeps the text as the model wrote it.
#[derive(Debug, Default, Clone)]
pub struct ToolSchemas(HashMap<String, HashMap<String, Value>>);

impl ToolSchemas {
    /// From the tools in OpenAI form (`[{type: function, function: {name, parameters}}]`).
    pub fn from_tools(tools: Option<&Value>) -> Self {
        let mut m = HashMap::new();
        for t in tools.and_then(Value::as_array).into_iter().flatten() {
            let f = &t["function"];
            let (Some(name), Some(props)) = (f["name"].as_str(), f["parameters"]["properties"].as_object()) else {
                continue;
            };
            let types = props.iter().map(|(k, v)| (k.clone(), v["type"].clone())).collect();
            m.insert(name.to_string(), types);
        }
        ToolSchemas(m)
    }

    /// A parameter's value from the text between its tags, as its declared type reads it. A parameter with no
    /// declared type keeps the old reading: JSON when the text is JSON, else the text.
    fn value(&self, function: &str, param: &str, raw: &str) -> Value {
        let ty = self.0.get(function).and_then(|p| p.get(param)).unwrap_or(&Value::Null);
        let types: Vec<&str> = match ty {
            Value::String(t) => vec![t.as_str()],
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            _ => return parse_value(raw),
        };
        if types.contains(&"null") && raw.trim() == "null" {
            return Value::Null;
        }
        if types.contains(&"string") && !types.iter().any(|t| matches!(*t, "object" | "array")) {
            return Value::String(raw.to_string());
        }
        // Numbers, booleans, objects and arrays are JSON; text that does not parse stays text, so the client sees
        // what the model wrote rather than nothing.
        parse_value(raw)
    }
}

pub fn parse_tool_calls(s: &str) -> (String, Vec<ToolCall>) {
    parse_tool_calls_with(s, &ToolSchemas::default())
}

pub fn parse_tool_calls_with(s: &str, schemas: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let mut calls = Vec::new();
    let mut rest = s;
    let mut text = String::new();
    while let Some(i) = rest.find(TOOL_START) {
        text.push_str(&rest[..i]);
        let after = &rest[i + TOOL_START.len()..];
        let Some(end) = after.find("</tool_call>") else {
            text.push_str(&rest[i..]);
            rest = "";
            break;
        };
        let body = &after[..end];
        if let Some(f) = body.find("<function=") {
            let fb = &body[f + "<function=".len()..];
            if let Some(gt) = fb.find('>') {
                let name = fb[..gt].trim().to_string();
                let mut args = serde_json::Map::new();
                let mut p = &fb[gt + 1..];
                while let Some(ps) = p.find("<parameter=") {
                    let pb = &p[ps + "<parameter=".len()..];
                    let Some(pgt) = pb.find('>') else { break };
                    let pname = pb[..pgt].trim().to_string();
                    let val_start = &pb[pgt + 1..];
                    let Some(pend) = val_start.find("</parameter>") else {
                        break;
                    };
                    let raw = val_start[..pend].strip_prefix('\n').unwrap_or(&val_start[..pend]);
                    let raw = raw.strip_suffix('\n').unwrap_or(raw);
                    let v = schemas.value(&name, &pname, raw);
                    args.insert(pname, v);
                    p = &val_start[pend + "</parameter>".len()..];
                }
                calls.push(ToolCall {
                    name,
                    arguments: Value::Object(args),
                });
            }
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    text.push_str(rest);
    (text.trim().to_string(), calls)
}

/// Hy4's calls: `<tool_call:opensource>NAME` then `<arg_key:opensource>K</arg_key:opensource>` and
/// `<arg_value:opensource>V</arg_value:opensource>` pairs. The template writes a non-string value as JSON, so the
/// declared types read the values as they do the Qwen calls.
fn parse_hy4_tool_calls(s: &str, schemas: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let between = |s: &str, open: &str, close: &str| -> Option<(usize, usize, usize)> {
        let a = s.find(open)? + open.len();
        let b = a + s[a..].find(close)?;
        Some((a, b, b + close.len()))
    };
    let mut calls = Vec::new();
    let mut text = String::new();
    let mut rest = s;
    while let Some(i) = rest.find(HY_CALL_START) {
        text.push_str(&rest[..i]);
        let after = &rest[i + HY_CALL_START.len()..];
        let Some(end) = after.find(HY_CALL_END) else {
            text.push_str(&rest[i..]);
            rest = "";
            break;
        };
        let body = &after[..end];
        let name = body[..body.find(HY_KEY_START).unwrap_or(body.len())].trim().to_string();
        let mut args = serde_json::Map::new();
        let mut p = body;
        while let Some((ka, kb, knext)) = between(p, HY_KEY_START, HY_KEY_END) {
            let key = p[ka..kb].trim().to_string();
            let Some((va, vb, vnext)) = between(&p[knext..], HY_VALUE_START, HY_VALUE_END) else {
                break;
            };
            let raw = &p[knext..][va..vb];
            args.insert(key.clone(), schemas.value(&name, &key, raw));
            p = &p[knext + vnext..];
        }
        let next = i + HY_CALL_START.len() + end + HY_CALL_END.len();
        if name.is_empty() {
            // Not a call the client could run: kept as text rather than dropped.
            text.push_str(&rest[i..next]);
        } else {
            calls.push(ToolCall {
                name,
                arguments: Value::Object(args),
            });
        }
        rest = &rest[next..];
    }
    text.push_str(rest);
    let text = text.replace(HY_CALLS_START, "").replace(HY_CALLS_END, "");
    (text.trim().to_string(), calls)
}

/// `thinking`: the prompt ended inside an open `<think>` block, so the output starts with reasoning.
pub fn parse_output(out: &str, thinking: bool, tools: bool) -> Parsed {
    parse_output_with(out, thinking, tools, &ToolSchemas::default())
}

/// `parse_output` with the request's tool schemas, which decide how each parameter's text is read.
pub fn parse_output_with(out: &str, thinking: bool, tools: bool, schemas: &ToolSchemas) -> Parsed {
    parse_output_in(Dialect::Qwen, out, thinking, tools, schemas)
}

/// `parse_output_with` for the tags of `dialect`.
pub fn parse_output_in(dialect: Dialect, out: &str, thinking: bool, tools: bool, schemas: &ToolSchemas) -> Parsed {
    let end = dialect.think_end();
    let (reasoning, content) = if thinking {
        match out.find(end) {
            Some(i) => (out[..i].trim().to_string(), out[i + end.len()..].to_string()),
            None => (out.trim().to_string(), String::new()),
        }
    } else {
        (String::new(), out.to_string())
    };
    let (content, tool_calls) = if tools {
        match dialect {
            Dialect::Qwen => parse_tool_calls_with(&content, schemas),
            Dialect::Hy4 => parse_hy4_tool_calls(&content, schemas),
        }
    } else {
        (content.trim().to_string(), vec![])
    };
    Parsed {
        reasoning,
        content,
        tool_calls,
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of one of `tags` (text that must be held back).
pub fn holdback(s: &str, tags: &[&str]) -> usize {
    let mut best = 0;
    for t in tags {
        for n in (1..t.len()).rev() {
            if n <= s.len() && s.is_char_boundary(s.len() - n) && t.starts_with(&s[s.len() - n..]) {
                best = best.max(n);
                break;
            }
        }
    }
    best
}

pub fn openai_tool_calls(calls: &[ToolCall], id_base: &str) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "id": format!("call_{id_base}_{i}"),
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments.to_string() }
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_channel_turn_into_reasoning_text_and_call() {
        let out = "to=self<|message|>plan it<|eom|><|start|>assistant to=calculator<|message|>\
                   <atem:function_calls>\n<atem:invoke name=\"add\">\n<atem:parameter name=\"a\">2</atem:parameter>\n\
                   <atem:parameter name=\"b\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let mut p = parse_channel_output(out, true, &ToolSchemas::default());
        assert_eq!(p.reasoning, "plan it");
        assert_eq!(p.content, "");
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "add");
        assert_eq!(p.tool_calls[0].arguments, json!({"a": 2, "b": 3}));
        p = parse_channel_output(out, false, &ToolSchemas::default());
        assert!(p.tool_calls.is_empty());
    }

    #[test]
    fn channel_text_segment_is_content() {
        let out = "to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Paris<|eot|>";
        let p = parse_channel_output(out, false, &ToolSchemas::default());
        assert_eq!(p.reasoning, "think");
        assert_eq!(p.content, "Paris");
    }

    #[test]
    fn channel_splitter_streams_segments_incrementally() {
        let mut s = ChannelSplitter::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        let pieces = [
            "to=self<|mes",
            "sage|>think a<|eom|><|start|>ass",
            "istant to=user<|message|>",
            "Paris<|e",
            "ot|>",
        ];
        for piece in pieces {
            for d in s.push(piece, false) {
                match d {
                    Delta::Reasoning(r) => reasoning.push_str(&r),
                    Delta::Content(c) => content.push_str(&c),
                }
            }
        }
        for d in s.push("", true) {
            match d {
                Delta::Reasoning(r) => reasoning.push_str(&r),
                Delta::Content(c) => content.push_str(&c),
            }
        }
        assert_eq!(reasoning, "think a");
        assert_eq!(content, "Paris");
    }

    #[test]
    fn splits_reasoning_and_tools() {
        let out = "let me think\n</think>\n\nI'll check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRoma\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let p = parse_output(out, true, true);
        assert_eq!(p.reasoning, "let me think");
        assert_eq!(p.content, "I'll check.");
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "get_weather");
        assert_eq!(p.tool_calls[0].arguments, json!({"city": "Roma", "days": 3}));
    }

    /// A call reaches the client with its parameters and keys in the order the model wrote them, so the history the
    /// client sends back renders to the generated text and the prompt cache carries on past it (#351).
    #[test]
    fn a_call_keeps_the_order_the_model_wrote() {
        let out = "<tool_call>\n<function=edit>\n<parameter=path>\na.ts\n</parameter>\n<parameter=edits>\n\
                   [{\"oldText\": \"x\", \"newText\": \"y\"}]\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_tool_calls(out);
        assert_eq!(
            calls[0].arguments.to_string(),
            r#"{"path":"a.ts","edits":[{"oldText":"x","newText":"y"}]}"#
        );
    }

    /// The calls of one agent run (#347): pi's `write` of a package.json reached the client as an object and was
    /// refused, four times for one file. A `string` parameter keeps the text; the other types still read as JSON.
    #[test]
    fn declared_types_decide_how_parameters_read() {
        let tools = json!([
            {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}, "timeout": {"type": "number"}}}}},
            {"type": "function", "function": {"name": "set", "parameters": {"type": "object", "properties": {
                "opts": {"type": "object"}, "flag": {"type": "boolean"}, "note": {"type": ["string", "null"]},
                "free": {}}}}}
        ]);
        let s = ToolSchemas::from_tools(Some(&tools));
        let call = |f: &str, params: &[(&str, &str)]| {
            let body: String = params
                .iter()
                .map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"))
                .collect();
            let out = format!("<tool_call>\n<function={f}>\n{body}</function>\n</tool_call>");
            parse_output_with(&out, false, true, &s).tool_calls.remove(0).arguments
        };
        let pkg = "{\n  \"name\": \"x\",\n  \"version\": \"1.0.0\"\n}";
        assert_eq!(
            call("write", &[("path", "package.json"), ("content", pkg)]),
            json!({"path": "package.json", "content": pkg})
        );
        assert_eq!(
            call("bash", &[("command", "true"), ("timeout", "120")]),
            json!({"command": "true", "timeout": 120})
        );
        assert_eq!(call("bash", &[("command", "42")]), json!({"command": "42"}));
        assert_eq!(
            call(
                "set",
                &[
                    ("opts", "{\"a\": 1}"),
                    ("flag", "false"),
                    ("note", "null"),
                    ("free", "[1, 2]")
                ]
            ),
            json!({"opts": {"a": 1}, "flag": false, "note": null, "free": [1, 2]})
        );
        assert_eq!(
            call("set", &[("note", "{\"keep\": \"text\"}")]),
            json!({"note": "{\"keep\": \"text\"}"})
        );
        // A tool the request did not declare keeps the old reading.
        assert_eq!(call("other", &[("x", "{\"a\": 1}")]), json!({"x": {"a": 1}}));
    }

    #[test]
    fn message_tokens_split_into_reasoning_text_and_calls() {
        let out = "<|message_model|><|content_thinking|>need a tool<|end_message|>\
<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Roma\"}}<|end_message|>\
<|message_model|><|content_text|>Ecco il meteo.<|end_message|><|content_model_end_sampling|>";
        let p = parse_message_output(out, true);
        assert_eq!(p.reasoning, "need a tool");
        assert_eq!(p.content, "Ecco il meteo.");
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "get_weather");
        assert_eq!(p.tool_calls[0].arguments, json!({ "city": "Roma" }));
        // Without tools declared the call is kept as text instead of being dropped.
        let p = parse_message_output(out, false);
        assert!(p.tool_calls.is_empty());
        assert!(p.content.contains("get_weather"));
    }

    #[test]
    fn message_splitter_streams_text_and_drops_the_call() {
        let out = "<|message_model|><|content_thinking|>think<|end_message|>\
<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{}}<|end_message|>\
<|message_model|><|content_text|>Ciao!<|end_message|>";
        let mut sp = MessageSplitter::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        // Byte by byte, the worst case for the holdback.
        let n = out.len();
        for (i, c) in out.char_indices() {
            let last = i + c.len_utf8() == n;
            for d in sp.push(&out[i..i + c.len_utf8()], last) {
                match d {
                    Delta::Reasoning(r) => reasoning.push_str(&r),
                    Delta::Content(c) => content.push_str(&c),
                }
            }
        }
        assert_eq!(reasoning, "think");
        assert_eq!(content, "Ciao!");
    }

    /// A Hy4 turn as its template writes it (#354): the reasoning, a line of text, two calls with typed values.
    #[test]
    fn hy4_turn_splits_into_reasoning_text_and_calls() {
        let tools = json!([
            {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}, "timeout": {"type": "number"}}}}}
        ]);
        let s = ToolSchemas::from_tools(Some(&tools));
        let out = "need two tools</think:opensource>Writing it.<tool_calls:opensource>\
<tool_call:opensource>write<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.json</arg_value:opensource>\
<arg_key:opensource>content</arg_key:opensource><arg_value:opensource>{\"a\": 1}</arg_value:opensource></tool_call:opensource>\
<tool_call:opensource>bash<arg_key:opensource>command</arg_key:opensource><arg_value:opensource>ls\n-la</arg_value:opensource>\
<arg_key:opensource>timeout</arg_key:opensource><arg_value:opensource>30</arg_value:opensource></tool_call:opensource>\
</tool_calls:opensource>";
        let p = parse_output_in(Dialect::Hy4, out, true, true, &s);
        assert_eq!(p.reasoning, "need two tools");
        assert_eq!(p.content, "Writing it.");
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(p.tool_calls[0].name, "write");
        assert_eq!(
            p.tool_calls[0].arguments,
            json!({"path": "a.json", "content": "{\"a\": 1}"})
        );
        assert_eq!(p.tool_calls[1].arguments, json!({"command": "ls\n-la", "timeout": 30}));
        // A turn without calls, and the Qwen reading of the same text, which knows none of these tags.
        let p = parse_output_in(Dialect::Hy4, "391 obviously</think:opensource>391.", true, true, &s);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("391 obviously", "391."));
        assert!(parse_output_with(out, true, true, &s).content.is_empty());
    }

    #[test]
    fn holdback_partial_tags() {
        assert_eq!(holdback("abc</thi", &[THINK_END]), 5);
        assert_eq!(holdback("abc", &[THINK_END]), 0);
        assert_eq!(holdback("x<", &[THINK_END, TOOL_START]), 1);
    }
}
