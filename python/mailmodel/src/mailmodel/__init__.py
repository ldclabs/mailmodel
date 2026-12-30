"""Compact statistical and heuristic email spam, phishing, BEC, and HTML sanitization model."""

from __future__ import annotations

import copy
import ctypes
import json
import pathlib
import sys
from typing import Any, Literal, Mapping, Sequence, TypedDict

__all__ = [
    "VERDICT_VERSION",
    "ENGINE_REV",
    "MailCategory",
    "CategoryAssessment",
    "GuardVerdict",
    "SanitizedHtml",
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
ENGINE_REV = 5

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

        lib.mailmodel_online_evaluate.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.mailmodel_online_evaluate.restype = ctypes.c_void_p

        lib.mailmodel_online_feedback.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.mailmodel_online_feedback.restype = ctypes.c_void_p

        lib.mailmodel_online_merge.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.mailmodel_online_merge.restype = ctypes.c_void_p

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


def _to_bytes(data: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return data.encode("utf-8")
    return bytes(data)


def engine_version() -> tuple[int, int]:
    """Return `(verdict_version, engine_rev)` from the native Rust engine."""
    packed = int(_Lib.get().mailmodel_engine_version())
    return ((packed >> 16) & 0xFFFF, packed & 0xFFFF)


def has_phishing_warning(verdict: Mapping[str, Any]) -> bool:
    """Return True when Track 1 reported Medium/High phishing risk and no `not_spam` override."""
    level = verdict.get("phishing", {}).get("level", "none")
    return level in ("medium", "high") and verdict.get("user_verdict") != "not_spam"


def score(message: Mapping[str, Any] | None = None, **kwargs: Any) -> GuardVerdict:
    """Score a structured email dictionary (or keyword arguments) statelessly."""
    lib = _Lib.get()
    payload_dict: dict[str, Any] = dict(message) if message is not None else {}
    if "from_" in kwargs:
        kwargs["from"] = kwargs.pop("from_")
    payload_dict.update(kwargs)
    raw = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
    return _read_buf(lib, lib.mailmodel_score_json(raw, len(raw)))


def score_eml(
    raw_eml: bytes | bytearray | memoryview | str,
    *,
    default_auth: str = "none",
    trusted_senders: Sequence[str] = (),
    known_correspondents: Sequence[str] = (),
) -> GuardVerdict:
    """Score raw RFC 5322 `.eml` bytes with automatic `Authentication-Results` parsing."""
    lib = _Lib.get()
    eml_bytes = _to_bytes(raw_eml)
    opts = json.dumps(
        {
            "default_auth": default_auth,
            "trusted_senders": list(trusted_senders),
            "known_correspondents": list(known_correspondents),
        },
        ensure_ascii=False,
    ).encode("utf-8")
    return _read_buf(
        lib,
        lib.mailmodel_score_eml(eml_bytes, len(eml_bytes), opts, len(opts)),
    )


def classify_category(
    message: Mapping[str, Any] | None = None, **kwargs: Any
) -> CategoryAssessment:
    """Classify a structured email into one of the 6 Gmail-style inbox categories."""
    return score(message, **kwargs)["category"]


def classify_category_eml(
    raw_eml: bytes | bytearray | memoryview | str,
    *,
    default_auth: str = "none",
    trusted_senders: Sequence[str] = (),
    known_correspondents: Sequence[str] = (),
) -> CategoryAssessment:
    """Classify raw RFC 5322 `.eml` bytes into one of the 6 Gmail-style inbox categories."""
    return score_eml(
        raw_eml,
        default_auth=default_auth,
        trusted_senders=trusted_senders,
        known_correspondents=known_correspondents,
    )["category"]


def sanitize_html(html: str, *, allow_remote_images: bool = False) -> SanitizedHtml:
    """Sanitize email HTML in a single pass and extract visible text and structural facts."""
    lib = _Lib.get()
    req = json.dumps(
        {"html": html, "allow_remote_images": allow_remote_images},
        ensure_ascii=False,
    ).encode("utf-8")
    return _read_buf(lib, lib.mailmodel_sanitize_html(req, len(req)))


class OnlineLearner:
    """Per-mailbox CRDT online spam learner and dedicated privacy-alias profile."""

    def __init__(
        self,
        *,
        seed: str = "mailmodel-default-seed",
        state: dict[str, Any] | None = None,
    ) -> None:
        self.seed = seed
        self.state: dict[str, Any] | None = copy.deepcopy(state)

    def score(
        self,
        message: Mapping[str, Any],
        *,
        message_id: str | None = None,
    ) -> GuardVerdict:
        lib = _Lib.get()
        req = json.dumps(
            {
                "seed": self.seed,
                "state": self.state,
                "message_id": message_id,
                "message": dict(message),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        return _read_buf(lib, lib.mailmodel_online_evaluate(req, len(req), None, 0))

    def score_eml(
        self,
        raw_eml: bytes | bytearray | memoryview | str,
        *,
        default_auth: str = "none",
        trusted_senders: Sequence[str] = (),
        known_correspondents: Sequence[str] = (),
        message_id: str | None = None,
    ) -> GuardVerdict:
        lib = _Lib.get()
        eml_bytes = _to_bytes(raw_eml)
        req = json.dumps(
            {
                "seed": self.seed,
                "state": self.state,
                "message_id": message_id,
                "options": {
                    "default_auth": default_auth,
                    "trusted_senders": list(trusted_senders),
                    "known_correspondents": list(known_correspondents),
                },
            },
            ensure_ascii=False,
        ).encode("utf-8")
        return _read_buf(
            lib,
            lib.mailmodel_online_evaluate(req, len(req), eml_bytes, len(eml_bytes)),
        )

    def feedback(
        self,
        message_id: str,
        label: str | None,
        message: Mapping[str, Any],
        *,
        now_days: int = 20_818,
    ) -> dict[str, Any]:
        lib = _Lib.get()
        req = json.dumps(
            {
                "seed": self.seed,
                "state": self.state,
                "message_id": message_id,
                "label": label,
                "now_days": now_days,
                "message": dict(message),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self.state = _read_buf(
            lib, lib.mailmodel_online_feedback(req, len(req), None, 0)
        )
        return self.state

    def merge(self, other_state: Mapping[str, Any]) -> dict[str, Any]:
        if self.state is None:
            self.state = copy.deepcopy(dict(other_state))
            return self.state
        lib = _Lib.get()
        req = json.dumps(
            {"left": self.state, "right": dict(other_state)},
            ensure_ascii=False,
        ).encode("utf-8")
        self.state = _read_buf(lib, lib.mailmodel_online_merge(req, len(req)))
        return self.state

    def to_dict(self) -> dict[str, Any] | None:
        return copy.deepcopy(self.state)
