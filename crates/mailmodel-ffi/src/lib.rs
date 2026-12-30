//! Universal C-ABI and `wasm32-unknown-unknown` FFI layer for `mailmodel`.
//!
//! Shared identically by:
//! - TypeScript / JavaScript (`packages/mailmodel`, via `WebAssembly.instantiate` with zero deps)
//! - Python (`python/mailmodel`, via stdlib `ctypes` with automatic GIL release and zero deps)

#![allow(clippy::missing_safety_doc)]

use mail_model::{
    AssumedAuth, EmlOptions, FeedbackLabel, MailGuardStateV1, MessageInput, TrustContext,
    derive_guard_salt, extract_message, extract_online_sketch, parse_eml, sanitize_html, score,
    score_eml, score_eml_with_context, score_with_state,
};
use serde::{Deserialize, Serialize};
use std::alloc::{Layout, alloc, dealloc};
use std::slice;

/// Opaque length-prefixed UTF-8 JSON buffer returned across the FFI boundary.
pub struct FfiBuf {
    data: Box<[u8]>,
    is_err: bool,
}

impl FfiBuf {
    fn ok_json<T: Serialize>(value: &T) -> *mut Self {
        match serde_json::to_vec(value) {
            Ok(bytes) => Box::into_raw(Box::new(Self {
                data: bytes.into_boxed_slice(),
                is_err: false,
            })),
            Err(err) => Self::err_msg(err.to_string()),
        }
    }

    fn err_msg(msg: impl Into<String>) -> *mut Self {
        Box::into_raw(Box::new(Self {
            data: msg.into().into_bytes().into_boxed_slice(),
            is_err: true,
        }))
    }
}

#[derive(Serialize)]
struct SanitizedHtmlOut {
    html: String,
    visible_text: String,
    blocked_remote_images: usize,
    total_images: u16,
    forms: u16,
    password_inputs: u16,
    meta_refreshes: u16,
    hidden_elements: u16,
    hidden_text_bytes: usize,
}

#[derive(Deserialize)]
struct SanitizeReq {
    html: String,
    #[serde(default, alias = "allowRemoteImages")]
    allow_remote_images: bool,
}

#[derive(Deserialize)]
struct OnlineEvalReq {
    #[serde(default)]
    seed: String,
    #[serde(default)]
    state: Option<MailGuardStateV1>,
    #[serde(default, alias = "messageId")]
    message_id: Option<String>,
    #[serde(default)]
    message: Option<MessageInput>,
    #[serde(default)]
    options: Option<EmlOptions>,
}

#[derive(Deserialize)]
struct OnlineFeedbackReq {
    #[serde(default)]
    seed: String,
    #[serde(default)]
    state: Option<MailGuardStateV1>,
    #[serde(alias = "messageId")]
    message_id: String,
    #[serde(default)]
    label: Option<FeedbackLabel>,
    #[serde(default = "default_now_days", alias = "nowDays")]
    now_days: u16,
    #[serde(default)]
    message: Option<MessageInput>,
}

fn default_now_days() -> u16 {
    20_818
}

#[derive(Deserialize)]
struct OnlineMergeReq {
    left: MailGuardStateV1,
    right: MailGuardStateV1,
}

/// Return the packed engine revision (`(VERDICT_VERSION << 16) | ENGINE_REV`).
#[unsafe(no_mangle)]
pub extern "C" fn mailmodel_engine_version() -> u32 {
    (u32::from(mail_model::VERDICT_VERSION) << 16) | u32::from(mail_model::ENGINE_REV)
}

/// Allocate `len` bytes in linear/native memory for passing input payloads from WASM hosts.
#[unsafe(no_mangle)]
pub extern "C" fn mailmodel_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    let Ok(layout) = Layout::from_size_align(len, 1) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Free an input buffer allocated with [`mailmodel_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_free(ptr: *mut u8, len: usize) {
    if len == 0 || ptr.is_null() {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 1) {
        unsafe { dealloc(ptr, layout) };
    }
}

/// Pointer to the UTF-8 payload inside an [`FfiBuf`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_buf_ptr(buf: *const FfiBuf) -> *const u8 {
    if buf.is_null() {
        return std::ptr::null();
    }
    let buf_ref = unsafe { &*buf };
    buf_ref.data.as_ptr()
}

/// Byte length of an [`FfiBuf`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_buf_len(buf: *const FfiBuf) -> usize {
    if buf.is_null() {
        return 0;
    }
    let buf_ref = unsafe { &*buf };
    buf_ref.data.len()
}

/// Returns `1` if [`FfiBuf`] holds an error string, `0` if it holds valid JSON output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_buf_is_err(buf: *const FfiBuf) -> u32 {
    if buf.is_null() {
        return 1;
    }
    u32::from(unsafe { (*buf).is_err })
}

/// Free an [`FfiBuf`] returned by any `mailmodel_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_buf_free(buf: *mut FfiBuf) {
    if !buf.is_null() {
        unsafe { drop(Box::from_raw(buf)) };
    }
}

unsafe fn bytes_arg<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("null input pointer with non-zero length".into());
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Score a JSON-serialized [`MessageInput`] and return a JSON [`GuardVerdict`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_score_json(ptr: *const u8, len: usize) -> *mut FfiBuf {
    let bytes = match unsafe { bytes_arg(ptr, len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let input: MessageInput = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(e) => return FfiBuf::err_msg(format!("invalid MessageInput JSON: {e}")),
    };
    let verdict = score(&input);
    FfiBuf::ok_json(&verdict)
}

/// Score raw RFC 5322 `.eml` bytes with optional JSON [`EmlOptions`] (empty slice uses defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_score_eml(
    eml_ptr: *const u8,
    eml_len: usize,
    opts_ptr: *const u8,
    opts_len: usize,
) -> *mut FfiBuf {
    let eml = match unsafe { bytes_arg(eml_ptr, eml_len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let opts_bytes = match unsafe { bytes_arg(opts_ptr, opts_len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let opts: EmlOptions = if opts_bytes.is_empty() {
        EmlOptions::default()
    } else {
        match serde_json::from_slice(opts_bytes) {
            Ok(v) => v,
            Err(e) => return FfiBuf::err_msg(format!("invalid EmlOptions JSON: {e}")),
        }
    };
    let verdict = score_eml(eml, &opts);
    FfiBuf::ok_json(&verdict)
}

/// Sanitize HTML (`{"html": "...", "allow_remote_images": false}`) and return safe HTML + facts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_sanitize_html(ptr: *const u8, len: usize) -> *mut FfiBuf {
    let bytes = match unsafe { bytes_arg(ptr, len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let req: SanitizeReq = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(e) => return FfiBuf::err_msg(format!("invalid SanitizeReq JSON: {e}")),
    };
    let res = sanitize_html(&req.html, req.allow_remote_images);
    FfiBuf::ok_json(&SanitizedHtmlOut {
        html: res.html,
        visible_text: res.facts.visible_text,
        blocked_remote_images: res.blocked_remote_images,
        total_images: res.facts.images,
        forms: res.facts.forms,
        password_inputs: res.facts.password_inputs,
        meta_refreshes: res.facts.meta_refreshes,
        hidden_elements: res.facts.hidden_elements,
        hidden_text_bytes: res.facts.hidden_text_bytes,
    })
}

/// Evaluate either a JSON [`MessageInput`] or raw `.eml` bytes against an [`OnlineLearner`] state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_online_evaluate(
    req_ptr: *const u8,
    req_len: usize,
    eml_ptr: *const u8,
    eml_len: usize,
) -> *mut FfiBuf {
    let req_bytes = match unsafe { bytes_arg(req_ptr, req_len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let eml_bytes = match unsafe { bytes_arg(eml_ptr, eml_len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let req: OnlineEvalReq = match serde_json::from_slice(req_bytes) {
        Ok(v) => v,
        Err(e) => return FfiBuf::err_msg(format!("invalid OnlineEvalReq JSON: {e}")),
    };
    let salt = derive_guard_salt(req.seed.as_bytes());
    let state = req.state.unwrap_or_default();
    let verdict = if !eml_bytes.is_empty() {
        let opts = req.options.unwrap_or_default();
        let mut trust = TrustContext::new();
        for s in &opts.trusted_senders {
            trust.add_trusted_sender(s);
        }
        for c in &opts.known_correspondents {
            trust.add_correspondent(c);
        }
        score_eml_with_context(
            eml_bytes,
            opts.default_auth,
            &trust,
            Some((&state, &salt)),
            req.message_id.as_deref(),
        )
    } else if let Some(msg) = req.message {
        score_with_state(&msg, &state, &salt, req.message_id.as_deref())
    } else {
        return FfiBuf::err_msg("either `message` or `eml` bytes must be provided");
    };
    FfiBuf::ok_json(&verdict)
}

/// Apply user feedback (`spam` / `not_spam` / `allowed` / `null` undo) and return updated `MailGuardStateV1` JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_online_feedback(
    req_ptr: *const u8,
    req_len: usize,
    eml_ptr: *const u8,
    eml_len: usize,
) -> *mut FfiBuf {
    let req_bytes = match unsafe { bytes_arg(req_ptr, req_len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let eml_bytes = match unsafe { bytes_arg(eml_ptr, eml_len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let req: OnlineFeedbackReq = match serde_json::from_slice(req_bytes) {
        Ok(v) => v,
        Err(e) => return FfiBuf::err_msg(format!("invalid OnlineFeedbackReq JSON: {e}")),
    };
    let salt = derive_guard_salt(req.seed.as_bytes());
    let mut state = req.state.unwrap_or_default();
    let msg_input = if !eml_bytes.is_empty() {
        parse_eml(eml_bytes, AssumedAuth::None).message
    } else {
        req.message.unwrap_or_default()
    };
    let sketch = msg_input.with_guard_message(|gm| {
        let extracted = extract_message(gm);
        if matches!(
            req.label,
            Some(FeedbackLabel::NotSpam | FeedbackLabel::Allowed)
        ) && let Some(rcpt) = gm.rcpt_to
        {
            state.record_approved_alias_domain(&salt, rcpt, &extracted.sender.registrable);
        }
        extract_online_sketch(&salt, &extracted)
    });
    state.apply_feedback(&salt, &req.message_id, req.now_days, req.label, &sketch);
    FfiBuf::ok_json(&state)
}

/// Merge two CRDT [`MailGuardStateV1`] snapshots commutatively and idempotently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_online_merge(ptr: *const u8, len: usize) -> *mut FfiBuf {
    let bytes = match unsafe { bytes_arg(ptr, len) } {
        Ok(b) => b,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let mut req: OnlineMergeReq = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(e) => return FfiBuf::err_msg(format!("invalid OnlineMergeReq JSON: {e}")),
    };
    req.left.merge_crdt(&req.right);
    FfiBuf::ok_json(&req.left)
}
