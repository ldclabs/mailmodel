"""Compact statistical and heuristic email spam, phishing, BEC, and HTML sanitization model."""

from __future__ import annotations

import ctypes
import json
import pathlib
import re
import sys
import threading
import weakref
from typing import Any, Literal, Mapping, Sequence, TypedDict

__all__ = [
    "VERDICT_VERSION",
    "ENGINE_REV",
    "MailCategory",
    "CategoryAssessment",
    "GuardVerdict",
    "SanitizedHtml",
    "Scorer",
    "OnlineLearner",
    "engine_version",
    "has_phishing_warning",
    "score",
    "score_eml",
    "classify_category",
    "classify_category_eml",
    "sanitize_html",
]

VERDICT_VERSION = 1
ENGINE_REV = 9

MailCategory = Literal[
    "primary",
    "purchases",
    "social",
    "updates",
    "forums",
    "promotions",
]


class CategoryAssessment(TypedDict):
    category: MailCategory
    confidence_bps: int


class GuardReason(TypedDict, total=False):
    code: str
    params: list[str]


class PhishingAssessment(TypedDict, total=False):
    level: str
    score: int
    reasons: list[GuardReason]


class SpamAssessment(TypedDict, total=False):
    level: str
    probability_bps: int
    flagged: bool
    protected_known_or_transactional: bool
    reasons: list[GuardReason]


class GuardVerdict(TypedDict, total=False):
    v: int
    engine_rev: int
    body_evaluated: bool
    reset_epoch: int
    phishing: PhishingAssessment
    spam: SpamAssessment
    category: CategoryAssessment
    user_verdict: str


class SanitizedHtml(TypedDict):
    html: str
    visible_text: str
    blocked_remote_images: int
    total_images: int
    forms: int
    password_inputs: int
    meta_refreshes: int
    hidden_elements: int
    hidden_text_bytes: int


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libmailmodel.dylib"
    if sys.platform == "win32":
        return "mailmodel.dll"
    return "libmailmodel.so"


def _locate_library() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve().parent
    lib_name = _lib_filename()
    bundled = here / "_native" / lib_name
    if bundled.is_file():
        return bundled

    # Workspace dev fallback when running directly from source tree without `pip install`.
    repo_root = here.parents[3]
    for candidate in (
        repo_root / "target" / "release" / lib_name,
        repo_root / "target" / "debug" / lib_name,
    ):
        if candidate.is_file():
            return candidate

    import os
    import subprocess

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        for profile in ("release", "debug"):
            cand = pathlib.Path(cargo_target) / profile / lib_name
            if cand.is_file():
                return cand

    if (repo_root / "Cargo.toml").is_file():
        try:
            meta_raw = subprocess.check_output(
                ["cargo", "metadata", "--no-deps", "--format-version", "1"],
                cwd=repo_root,
                text=True,
            )
            tdir = pathlib.Path(json.loads(meta_raw)["target_directory"])
            for profile in ("release", "debug"):
                cand = tdir / profile / lib_name
                if cand.is_file():
                    return cand
        except Exception:
            pass

    raise FileNotFoundError(
        f"Could not find {lib_name}; run `cargo build --release -p mailmodel-ffi` or `pip install ./python/mailmodel`."
    )


class _Lib:
    _instance: ctypes.CDLL | None = None

    @classmethod
    def get(cls) -> ctypes.CDLL:
        if cls._instance is not None:
            return cls._instance
        lib = ctypes.CDLL(str(_locate_library()))
        lib.mailmodel_engine_version.argtypes = []
        lib.mailmodel_engine_version.restype = ctypes.c_uint32

        lib.mailmodel_buf_ptr.argtypes = [ctypes.c_void_p]
        lib.mailmodel_buf_ptr.restype = ctypes.c_void_p
        lib.mailmodel_buf_len.argtypes = [ctypes.c_void_p]
        lib.mailmodel_buf_len.restype = ctypes.c_size_t
        lib.mailmodel_buf_is_err.argtypes = [ctypes.c_void_p]
        lib.mailmodel_buf_is_err.restype = ctypes.c_uint32
        lib.mailmodel_buf_free.argtypes = [ctypes.c_void_p]
        lib.mailmodel_buf_free.restype = None

        lib.mailmodel_score_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.mailmodel_score_json.restype = ctypes.c_void_p

        lib.mailmodel_score_eml.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.mailmodel_score_eml.restype = ctypes.c_void_p

        lib.mailmodel_sanitize_html.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.mailmodel_sanitize_html.restype = ctypes.c_void_p

        lib.mailmodel_classify.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
        ]
        lib.mailmodel_classify.restype = ctypes.c_void_p
        lib.mailmodel_session_new.argtypes = []
        lib.mailmodel_session_new.restype = ctypes.c_void_p
        lib.mailmodel_session_free.argtypes = [ctypes.c_void_p]
        lib.mailmodel_session_free.restype = None
        lib.mailmodel_session_call.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.mailmodel_session_call.restype = ctypes.c_void_p

        cls._instance = lib
        return lib


def _read_buf(lib: ctypes.CDLL, buf: int | None) -> Any:
    if not buf:
        raise RuntimeError("mailmodel returned null buffer")
    try:
        ptr = lib.mailmodel_buf_ptr(buf)
        length = lib.mailmodel_buf_len(buf)
        is_err = lib.mailmodel_buf_is_err(buf) != 0
        raw = ctypes.string_at(ptr, length) if length > 0 else b""
        text = raw.decode("utf-8", errors="replace")
        if is_err:
            raise ValueError(text)
        return json.loads(text)
    finally:
        lib.mailmodel_buf_free(buf)


def _utf8(text: str) -> bytes:
    """Encode `text`. Lone surrogates, left by `surrogateescape` decoding, become U+FFFD."""
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return re.sub("[\ud800-\udfff]", "\ufffd", text).encode("utf-8")


def _json(value: Any) -> bytes:
    return _utf8(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _eml_options(
    default_auth: str, trusted_senders: Sequence[str], known_correspondents: Sequence[str],
    trusted_authserv_ids: Sequence[str],
) -> dict[str, Any]:
    return {
        "default_auth": default_auth,
        "trusted_senders": list(trusted_senders),
        "known_correspondents": list(known_correspondents),
        "trusted_authserv_ids": list(trusted_authserv_ids),
    }


def _to_bytes(data: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        # `surrogateescape` text holds the original bytes of the message.
        try:
            return data.encode("utf-8", "surrogateescape")
        except UnicodeEncodeError:
            return _utf8(data)
    return bytes(data)


def engine_version() -> tuple[int, int]:
    """Return `(verdict_version, engine_rev)` from the native Rust engine."""
    packed = int(_Lib.get().mailmodel_engine_version())
    return ((packed >> 16) & 0xFFFF, packed & 0xFFFF)


def has_phishing_warning(verdict: Mapping[str, Any]) -> bool:
    """Return True when Track 1 reported Medium/High phishing risk and no `not_spam` override."""
    level = verdict.get("phishing", {}).get("level", "none")
    return level in ("medium", "high") and verdict.get("user_verdict") != "not_spam"


def _merge_message_kwargs(
    message: Mapping[str, Any] | None, kwargs: dict[str, Any]
) -> dict[str, Any]:
    data: dict[str, Any] = dict(message) if message is not None else {}
    if "from_" in kwargs:
        kwargs["from"] = kwargs.pop("from_")
    data.update(kwargs)
    return data


def score(message: Mapping[str, Any] | None = None, **kwargs: Any) -> GuardVerdict:
    """Score a structured email dictionary (or keyword arguments) statelessly."""
    lib = _Lib.get()
    payload_dict = _merge_message_kwargs(message, kwargs)
    raw = _json(payload_dict)
    return _read_buf(lib, lib.mailmodel_score_json(raw, len(raw)))


def score_eml(
    raw_eml: bytes | bytearray | memoryview | str,
    *,
    default_auth: str = "none",
    trusted_senders: Sequence[str] = (),
    known_correspondents: Sequence[str] = (),
    trusted_authserv_ids: Sequence[str] = (),
) -> GuardVerdict:
    """Score raw RFC 5322 `.eml` bytes with automatic `Authentication-Results` parsing.

    `trusted_authserv_ids` names your receiving servers (`"mx.example.com"`). Headers under any other
    name are then ignored as forged. Without it the topmost header is believed, which is safe only
    behind a server that always writes its own.
    """
    lib = _Lib.get()
    eml_bytes = _to_bytes(raw_eml)
    opts = _json(_eml_options(
        default_auth, trusted_senders, known_correspondents, trusted_authserv_ids
    ))
    return _read_buf(
        lib,
        lib.mailmodel_score_eml(eml_bytes, len(eml_bytes), opts, len(opts)),
    )


def classify_category(
    message: Mapping[str, Any] | None = None, **kwargs: Any
) -> CategoryAssessment:
    """Classify a structured email into one of the 6 Gmail-style inbox categories."""
    lib = _Lib.get()
    data = _merge_message_kwargs(message, kwargs)
    raw = _json(data)
    return _read_buf(lib, lib.mailmodel_classify(raw, len(raw), None, 0, 0))


def classify_category_eml(
    raw_eml: bytes | bytearray | memoryview | str,
    *,
    default_auth: str = "none",
    trusted_senders: Sequence[str] = (),
    known_correspondents: Sequence[str] = (),
    trusted_authserv_ids: Sequence[str] = (),
) -> CategoryAssessment:
    """Classify raw RFC 5322 `.eml` bytes into one of the 6 Gmail-style inbox categories."""
    lib = _Lib.get()
    raw = _to_bytes(raw_eml)
    opts = _json(_eml_options(
        default_auth, trusted_senders, known_correspondents, trusted_authserv_ids
    ))
    return _read_buf(lib, lib.mailmodel_classify(opts, len(opts), raw, len(raw), 1))


def sanitize_html(html: str, *, allow_remote_images: bool = False) -> SanitizedHtml:
    """Sanitize email HTML in a single pass and extract visible text and structural facts."""
    lib = _Lib.get()
    req = _json({"html": html, "allow_remote_images": allow_remote_images})
    return _read_buf(lib, lib.mailmodel_sanitize_html(req, len(req)))


class Scorer:
    """Reusable Rust scoring context. Contact lists are indexed once."""

    def __init__(
        self, *, trusted_senders: Sequence[str] = (),
        known_correspondents: Sequence[str] = (),
        trusted_authserv_ids: Sequence[str] = (),
        _seed: str | None = None, _state: Mapping[str, Any] | None = None,
    ) -> None:
        self._lib = _Lib.get()
        self._lock = threading.Lock()
        self._handle = self._lib.mailmodel_session_new()
        if not self._handle:
            raise MemoryError("mailmodel session allocation failed")
        self._free = weakref.finalize(self, self._lib.mailmodel_session_free, self._handle)
        try:
            self._call("init", seed=_seed, state=_state, options={
                "trusted_senders": list(trusted_senders),
                "known_correspondents": list(known_correspondents),
                "trusted_authserv_ids": list(trusted_authserv_ids),
            })
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release the Rust handle. Repeated calls are harmless."""
        with self._lock:
            self._free()

    def _call(self, op: str, eml: bytes = b"", **kwargs: Any) -> Any:
        req = _json({"op": op, **kwargs})
        # ctypes releases the GIL. The handle is exclusively borrowed by Rust
        # until the call returns. Other mailbox instances can run in parallel.
        with self._lock:
            if not self._free.alive:
                raise RuntimeError("mailmodel session is closed")
            buf = self._lib.mailmodel_session_call(self._handle, req, len(req), eml, len(eml))
        return _read_buf(self._lib, buf)

    def score(
        self,
        message: Mapping[str, Any] | None = None,
        *,
        message_id: str | None = None,
        **kwargs: Any,
    ) -> GuardVerdict:
        return self._call(
            "score",
            message=_merge_message_kwargs(message, kwargs),
            message_id=message_id,
        )

    def score_eml(
        self, raw_eml: bytes | bytearray | memoryview | str, *,
        default_auth: str = "none", trusted_senders: Sequence[str] = (),
        known_correspondents: Sequence[str] = (), trusted_authserv_ids: Sequence[str] = (),
        message_id: str | None = None,
    ) -> GuardVerdict:
        return self._call("eml", _to_bytes(raw_eml), message_id=message_id, options=_eml_options(
            default_auth, trusted_senders, known_correspondents, trusted_authserv_ids
        ))

    def classify_category(
        self, message: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> CategoryAssessment:
        """Classify a structured email using this scorer's pre-indexed contacts."""
        return self._call("classify", message=_merge_message_kwargs(message, kwargs))

    def classify_category_eml(
        self,
        raw_eml: bytes | bytearray | memoryview | str,
        *,
        default_auth: str = "none",
        trusted_senders: Sequence[str] = (),
        known_correspondents: Sequence[str] = (),
        trusted_authserv_ids: Sequence[str] = (),
    ) -> CategoryAssessment:
        """Classify raw RFC 5322 `.eml` bytes using this scorer's pre-indexed contacts."""
        return self._call(
            "classify_eml",
            _to_bytes(raw_eml),
            options=_eml_options(
                default_auth, trusted_senders, known_correspondents, trusted_authserv_ids
            ),
        )


class OnlineLearner(Scorer):
    """Thread-safe persistent learner. Returned snapshots are detached copies."""

    def __init__(
        self, *, seed: str = "mailmodel-default-seed",
        state: dict[str, Any] | None = None,
        trusted_senders: Sequence[str] = (), known_correspondents: Sequence[str] = (),
        trusted_authserv_ids: Sequence[str] = (),
    ) -> None:
        self.seed = seed
        super().__init__(trusted_senders=trusted_senders, known_correspondents=known_correspondents,
                         trusted_authserv_ids=trusted_authserv_ids, _seed=seed, _state=state)

    @property
    def state(self) -> dict[str, Any] | None:
        return self.to_dict()

    def feedback(
        self, message_id: str, label: str | None, message: Mapping[str, Any], *,
        now_days: int | None = None,
    ) -> dict[str, Any]:
        return self._call("feedback", message_id=message_id, label=label,
                          message=dict(message), now_days=now_days)

    def record_feedback(
        self, message_id: str, label: str | None, message: Mapping[str, Any], *,
        now_days: int | None = None,
    ) -> None:
        """Record a vote without serializing a snapshot for each message."""
        self._call("feedback", message_id=message_id, label=label, message=dict(message),
                   now_days=now_days, skip_export=True)

    def merge(self, other_state: Mapping[str, Any]) -> dict[str, Any]:
        return self._call("merge", state=dict(other_state))

    def reset_learned(self) -> None:
        self._call("reset", skip_export=True)

    def to_dict(self) -> dict[str, Any] | None:
        return self._call("export")
