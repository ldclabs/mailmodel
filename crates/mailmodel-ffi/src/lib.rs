//! Universal C-ABI and `wasm32-unknown-unknown` FFI layer for `mailmodel`.
//!
//! Shared identically by:
//! - TypeScript / JavaScript (`packages/mailmodel`, via `WebAssembly.instantiate` with zero deps)
//! - Python (`python/mailmodel`, via stdlib `ctypes` with automatic GIL release and zero deps)

#![allow(clippy::missing_safety_doc)]

use mail_model::{
    AssumedAuth, EmlOptions, FeedbackLabel, MailGuardStateV1, MessageInput, TrustContext,
    classify_category, classify_category_eml_with_context, derive_guard_salt, evaluate,
    extract_message, extract_online_sketch, parse_eml, sanitize_html, score, score_eml,
    score_eml_with_context,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::alloc::{Layout, alloc, dealloc};
use std::borrow::Cow;
use std::slice;
use zeroize::Zeroize;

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
    html: Option<String>,
    #[serde(default, alias = "allowRemoteImages")]
    allow_remote_images: Option<bool>,
}

fn today(day: Option<u16>) -> Result<u16, &'static str> {
    if let Some(day) = day {
        return Ok(day);
    }
    #[cfg(target_arch = "wasm32")]
    {
        Err("WASM host must supply now_days")
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| "system clock predates Unix epoch")?
            .as_secs();
        u16::try_from(secs / 86_400).map_err(|_| "day counter out of range")
    }
}

fn feedback(
    state: &mut MailGuardStateV1,
    salt: &[u8; 16],
    id: &str,
    label: Option<FeedbackLabel>,
    day: u16,
    input: &MessageInput,
) {
    input.with_guard_message(|gm| {
        let extracted = extract_message(gm);
        let sketch = extract_online_sketch(salt, &extracted);
        if state.apply_feedback(salt, id, day, label, &sketch)
            && matches!(label, Some(FeedbackLabel::NotSpam | FeedbackLabel::Allowed))
            && let Some(rcpt) = gm.rcpt_to
        {
            state.record_approved_alias_domain(salt, rcpt, &extracted.sender.registrable);
        }
    });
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
    unsafe { &*buf }.data.as_ptr()
}

/// Byte length of an [`FfiBuf`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_buf_len(buf: *const FfiBuf) -> usize {
    if buf.is_null() {
        return 0;
    }
    unsafe { &*buf }.data.len()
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

unsafe fn parse_json_arg<T: DeserializeOwned>(
    ptr: *const u8,
    len: usize,
    label: &str,
) -> Result<T, String> {
    let bytes = unsafe { bytes_arg(ptr, len)? };
    serde_json::from_slice(bytes).map_err(|e| format!("invalid {label} JSON: {e}"))
}

/// Score a JSON-serialized [`MessageInput`] and return a JSON [`GuardVerdict`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_score_json(ptr: *const u8, len: usize) -> *mut FfiBuf {
    match unsafe { parse_json_arg::<MessageInput>(ptr, len, "MessageInput") } {
        Ok(input) => FfiBuf::ok_json(&score(&input)),
        Err(e) => FfiBuf::err_msg(e),
    }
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
    let opts: EmlOptions = if opts_len == 0 {
        EmlOptions::default()
    } else {
        match unsafe { parse_json_arg(opts_ptr, opts_len, "EmlOptions") } {
            Ok(v) => v,
            Err(e) => return FfiBuf::err_msg(e),
        }
    };
    FfiBuf::ok_json(&score_eml(eml, &opts))
}

/// Classify either structured JSON or an EML with JSON options.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_classify(
    ptr: *const u8,
    len: usize,
    eml: *const u8,
    eml_len: usize,
    is_raw: u32,
) -> *mut FfiBuf {
    if is_raw == 0 {
        match unsafe { parse_json_arg::<MessageInput>(ptr, len, "MessageInput") } {
            Ok(input) => FfiBuf::ok_json(&classify_category(&input)),
            Err(e) => FfiBuf::err_msg(e),
        }
    } else {
        let raw = match unsafe { bytes_arg(eml, eml_len) } {
            Ok(b) => b,
            Err(e) => return FfiBuf::err_msg(e),
        };
        let opts: EmlOptions = match unsafe { parse_json_arg(ptr, len, "EmlOptions") } {
            Ok(v) => v,
            Err(e) => return FfiBuf::err_msg(e),
        };
        FfiBuf::ok_json(&classify_category_eml_with_context(
            raw,
            opts.default_auth,
            &opts.trust_context(),
        ))
    }
}

/// Sanitize HTML (`{"html": "...", "allow_remote_images": false}`) and return safe HTML + facts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_sanitize_html(ptr: *const u8, len: usize) -> *mut FfiBuf {
    let req: SanitizeReq = match unsafe { parse_json_arg(ptr, len, "SanitizeReq") } {
        Ok(v) => v,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let res = sanitize_html(
        req.html.as_deref().unwrap_or_default(),
        req.allow_remote_images.unwrap_or_default(),
    );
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

/// A handle belongs to a single SDK instance. Hosts serialize calls per handle.
#[derive(Default)]
pub struct Session {
    trust: TrustContext,
    salt: Option<[u8; 16]>,
    state: Option<MailGuardStateV1>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.salt.zeroize();
        self.state.zeroize();
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Init,
    Score,
    Eml,
    Classify,
    ClassifyEml,
    Feedback,
    Merge,
    Export,
    Reset,
}

#[derive(Deserialize)]
struct Request {
    op: Operation,
    seed: Option<String>,
    options: Option<EmlOptions>,
    message: Option<MessageInput>,
    message_id: Option<String>,
    label: Option<FeedbackLabel>,
    now_days: Option<u16>,
    state: Option<MailGuardStateV1>,
    #[serde(default)]
    skip_export: bool,
}

impl Session {
    fn effective_trust<'a>(
        &'a self,
        trusted: &[String],
        known: &[String],
        authserv_ids: &[String],
    ) -> Cow<'a, TrustContext> {
        if trusted.is_empty() && known.is_empty() && authserv_ids.is_empty() {
            return Cow::Borrowed(&self.trust);
        }
        let mut extended = self.trust.clone();
        for entry in trusted {
            extended.add_trusted_sender(entry);
        }
        for entry in known {
            extended.add_correspondent(entry);
        }
        for id in authserv_ids {
            extended.add_trusted_authserv_id(id);
        }
        Cow::Owned(extended)
    }

    fn run(&mut self, mut req: Request, raw: &[u8]) -> Result<*mut FfiBuf, &'static str> {
        if let Some(state) = &req.state {
            state.validate()?;
        }
        let opts = req.options.unwrap_or_default();
        match req.op {
            Operation::Init => {
                let salt = req.seed.as_ref().map(|s| derive_guard_salt(s.as_bytes()));
                req.seed.zeroize();
                *self = Self {
                    trust: opts.trust_context(),
                    salt,
                    state: req.state,
                };
                return Ok(FfiBuf::ok_json(&()));
            }
            Operation::Score | Operation::Eml => {
                let online = self.state.as_ref().zip(self.salt.as_ref());
                let id = req.message_id.as_deref();
                let (trusted, known) = if let Some(msg) = &req.message {
                    (&msg.trusted_senders, &msg.known_correspondents)
                } else {
                    (&opts.trusted_senders, &opts.known_correspondents)
                };
                let trust = self.effective_trust(trusted, known, &opts.trusted_authserv_ids);
                let verdict = if matches!(req.op, Operation::Eml) {
                    score_eml_with_context(raw, opts.default_auth, &trust, online, id)
                } else {
                    req.message
                        .ok_or("message required")?
                        .with_guard_message(|m| evaluate(m, &*trust, online, id))
                };
                return Ok(FfiBuf::ok_json(&verdict));
            }
            Operation::Classify | Operation::ClassifyEml => {
                let (trusted, known) = if let Some(msg) = &req.message {
                    (&msg.trusted_senders, &msg.known_correspondents)
                } else {
                    (&opts.trusted_senders, &opts.known_correspondents)
                };
                let trust = self.effective_trust(trusted, known, &opts.trusted_authserv_ids);
                let assessment = if matches!(req.op, Operation::ClassifyEml) {
                    classify_category_eml_with_context(raw, opts.default_auth, &trust)
                } else {
                    let msg = req.message.ok_or("message required")?;
                    trust.classify_category(&msg)
                };
                return Ok(FfiBuf::ok_json(&assessment));
            }
            Operation::Feedback => {
                let salt = self.salt.as_ref().ok_or("learner required")?;
                let input = match req.message {
                    Some(msg) => msg,
                    None if !raw.is_empty() => parse_eml(raw, AssumedAuth::None).message,
                    None => return Err("message required"),
                };
                let id = req.message_id.as_deref().ok_or("message_id required")?;
                let day = today(req.now_days)?;
                feedback(
                    self.state.get_or_insert_default(),
                    salt,
                    id,
                    req.label,
                    day,
                    &input,
                );
            }
            Operation::Merge => {
                let rhs = req.state.ok_or("state required")?;
                self.state.get_or_insert_default().merge_crdt(&rhs);
            }
            Operation::Reset => self.state.get_or_insert_default().reset_learned(),
            Operation::Export => {}
        }
        Ok(if req.skip_export {
            FfiBuf::ok_json(&())
        } else {
            FfiBuf::ok_json(&self.state)
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mailmodel_session_new() -> *mut Session {
    Box::into_raw(Box::default())
}

/// # Safety
/// Use a live handle exclusively for this call and readable buffers of the specified lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_session_call(
    handle: *mut Session,
    req_ptr: *const u8,
    req_len: usize,
    eml_ptr: *const u8,
    eml_len: usize,
) -> *mut FfiBuf {
    let Some(session) = (unsafe { handle.as_mut() }) else {
        return FfiBuf::err_msg("closed session");
    };
    let request: Request = match unsafe { parse_json_arg(req_ptr, req_len, "session request") } {
        Ok(r) => r,
        Err(e) => return FfiBuf::err_msg(e),
    };
    let eml = match unsafe { bytes_arg(eml_ptr, eml_len) } {
        Ok(r) => r,
        Err(e) => return FfiBuf::err_msg(e),
    };
    session.run(request, eml).unwrap_or_else(FfiBuf::err_msg)
}

/// # Safety
/// The handle must come from mailmodel_session_new and may only be freed once, outside any call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mailmodel_session_free(handle: *mut Session) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
