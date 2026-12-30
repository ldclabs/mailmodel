import type {
  CategoryAssessment,
  EmlOptions,
  FeedbackLabel,
  GuardVerdict,
  MailGuardState,
  MessageInput,
  SanitizedHtml,
} from "./types.js";

export * from "./types.js";

interface WasmExports {
  memory: WebAssembly.Memory;
  mailmodel_engine_version(): number;
  mailmodel_alloc(len: number): number;
  mailmodel_free(ptr: number, len: number): void;
  mailmodel_buf_ptr(buf: number): number;
  mailmodel_buf_len(buf: number): number;
  mailmodel_buf_is_err(buf: number): number;
  mailmodel_buf_free(buf: number): void;
  mailmodel_score_json(ptr: number, len: number): number;
  mailmodel_score_eml(
    emlPtr: number,
    emlLen: number,
    optsPtr: number,
    optsLen: number
  ): number;
  mailmodel_sanitize_html(ptr: number, len: number): number;
  mailmodel_online_evaluate(
    reqPtr: number,
    reqLen: number,
    emlPtr: number,
    emlLen: number
  ): number;
  mailmodel_online_feedback(
    reqPtr: number,
    reqLen: number,
    emlPtr: number,
    emlLen: number
  ): number;
  mailmodel_online_merge(ptr: number, len: number): number;
}

export const VERDICT_VERSION = 1;
export const ENGINE_REV = 5;

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let wasmExports: WasmExports | null = null;

export type WasmInitSource =
  | WebAssembly.Module
  | BufferSource
  | Response
  | URL
  | string;

/**
 * Asynchronously initialize the `mailmodel` WebAssembly module (recommended in Browsers
 * and Cloudflare Workers: `import wasm from "mailmodel/wasm"; await init(wasm);`).
 */
export async function init(source?: WasmInitSource): Promise<void> {
  if (wasmExports && !source) return;
  if (!source) {
    ensureExports();
    return;
  }
  if (source instanceof WebAssembly.Module) {
    const inst = await WebAssembly.instantiate(source, {});
    wasmExports = inst.exports as unknown as WasmExports;
    return;
  }
  if (typeof Response !== "undefined" && source instanceof Response) {
    const res = await WebAssembly.instantiateStreaming(source, {});
    wasmExports = res.instance.exports as unknown as WasmExports;
    return;
  }
  if (typeof source === "string" || source instanceof URL) {
    const resp = await fetch(source);
    const bytes = await resp.arrayBuffer();
    const res = await WebAssembly.instantiate(bytes, {});
    wasmExports = res.instance.exports as unknown as WasmExports;
    return;
  }
  const res = await WebAssembly.instantiate(source as BufferSource, {});
  const inst = "instance" in res ? res.instance : res;
  wasmExports = inst.exports as unknown as WasmExports;
}

/**
 * Synchronously initialize the `mailmodel` WebAssembly module from bytes or a `WebAssembly.Module`.
 */
export function initSync(source: WebAssembly.Module | BufferSource): void {
  const mod =
    source instanceof WebAssembly.Module
      ? source
      : new WebAssembly.Module(source);
  const inst = new WebAssembly.Instance(mod, {});
  wasmExports = inst.exports as unknown as WasmExports;
}

function ensureExports(): WasmExports {
  if (wasmExports) return wasmExports;
  const proc = (globalThis as Record<string, unknown>).process as
    | { getBuiltinModule?: (name: string) => unknown }
    | undefined;
  const fs = proc?.getBuiltinModule?.("node:fs") as
    | { readFileSync(path: URL): Uint8Array; existsSync(path: URL): boolean }
    | undefined;
  if (!fs) {
    throw new Error(
      "mailmodel WASM is not initialized; call `await init(wasmSource)` first in browser/edge environments."
    );
  }
  const candidates = [
    new URL("./mailmodel.wasm", import.meta.url),
    new URL("../dist/mailmodel.wasm", import.meta.url),
  ];
  for (const url of candidates) {
    if (fs.existsSync(url)) {
      initSync(fs.readFileSync(url));
      return wasmExports!;
    }
  }
  throw new Error(
    "mailmodel.wasm not found; run `pnpm build` to compile the WebAssembly module."
  );
}

function withBytes<T>(
  wasm: WasmExports,
  bytes: Uint8Array,
  fn: (ptr: number, len: number) => T
): T {
  const len = bytes.byteLength;
  if (len === 0) return fn(0, 0);
  const ptr = wasm.mailmodel_alloc(len);
  if (!ptr) throw new Error("mailmodel_alloc failed");
  try {
    new Uint8Array(wasm.memory.buffer, ptr, len).set(bytes);
    return fn(ptr, len);
  } finally {
    wasm.mailmodel_free(ptr, len);
  }
}

function readFfiJson<T>(wasm: WasmExports, buf: number): T {
  if (!buf) throw new Error("mailmodel returned null buffer");
  try {
    const ptr = wasm.mailmodel_buf_ptr(buf);
    const len = wasm.mailmodel_buf_len(buf);
    const isErr = wasm.mailmodel_buf_is_err(buf) !== 0;
    const text = decoder.decode(new Uint8Array(wasm.memory.buffer, ptr, len));
    if (isErr) throw new Error(text);
    return JSON.parse(text) as T;
  } finally {
    wasm.mailmodel_buf_free(buf);
  }
}

function toBytes(raw: Uint8Array | ArrayBuffer | string): Uint8Array {
  if (typeof raw === "string") return encoder.encode(raw);
  if (raw instanceof Uint8Array) return raw;
  return new Uint8Array(raw);
}

/** Packed `(VERDICT_VERSION << 16) | ENGINE_REV` reported by the WASM engine. */
export function engineVersion(): { verdictVersion: number; engineRev: number } {
  const packed = ensureExports().mailmodel_engine_version();
  return {
    verdictVersion: (packed >>> 16) & 0xffff,
    engineRev: packed & 0xffff,
  };
}

/** True when Track 1 detected Medium or High phishing risk (and user hasn't marked `not_spam`). */
export function hasPhishingWarning(verdict: GuardVerdict): boolean {
  return (
    (verdict.phishing.level === "medium" ||
      verdict.phishing.level === "high") &&
    verdict.user_verdict !== "not_spam"
  );
}

/** Score a structured email object statelessly. */
export function score(input: MessageInput): GuardVerdict {
  const wasm = ensureExports();
  const payload = encoder.encode(JSON.stringify(input));
  return withBytes(wasm, payload, (ptr, len) =>
    readFfiJson<GuardVerdict>(wasm, wasm.mailmodel_score_json(ptr, len))
  );
}

/** Classify a structured email into one of the 6 Gmail-style inbox categories. */
export function classifyCategory(input: MessageInput): CategoryAssessment {
  return score(input).category;
}

/** Score raw RFC 5322 `.eml` bytes (or string) with automatic `Authentication-Results` parsing. */
export function scoreEml(
  rawEml: Uint8Array | ArrayBuffer | string,
  options?: EmlOptions
): GuardVerdict {
  const wasm = ensureExports();
  const emlBytes = toBytes(rawEml);
  const optBytes = options
    ? encoder.encode(JSON.stringify(options))
    : new Uint8Array(0);
  return withBytes(wasm, emlBytes, (ePtr, eLen) =>
    withBytes(wasm, optBytes, (oPtr, oLen) =>
      readFfiJson<GuardVerdict>(
        wasm,
        wasm.mailmodel_score_eml(ePtr, eLen, oPtr, oLen)
      )
    )
  );
}

/** Classify raw RFC 5322 `.eml` bytes (or string) into one of the 6 Gmail-style inbox categories. */
export function classifyCategoryEml(
  rawEml: Uint8Array | ArrayBuffer | string,
  options?: EmlOptions
): CategoryAssessment {
  return scoreEml(rawEml, options).category;
}

/** Sanitize email HTML in a single pass and extract visible text and structural facts. */
export function sanitizeHtml(
  html: string,
  allowRemoteImages = false
): SanitizedHtml {
  const wasm = ensureExports();
  const payload = encoder.encode(
    JSON.stringify({ html, allow_remote_images: allowRemoteImages })
  );
  return withBytes(wasm, payload, (ptr, len) =>
    readFfiJson<SanitizedHtml>(wasm, wasm.mailmodel_sanitize_html(ptr, len))
  );
}

/**
 * Per-mailbox CRDT online spam learner & dedicated privacy-alias profile.
 * State can be serialized via `toJSON()` and merged commutatively across devices via `merge()`.
 */
export class OnlineLearner {
  private readonly seed: string;
  private state: MailGuardState | null;

  constructor(options?: { seed?: string; state?: MailGuardState | null }) {
    this.seed = options?.seed ?? "mailmodel-default-seed";
    this.state = options?.state ?? null;
  }

  /** Score a structured message using both the static `DMG4` model and learned user feedback. */
  score(input: MessageInput, messageId?: string): GuardVerdict {
    const wasm = ensureExports();
    const req = encoder.encode(
      JSON.stringify({
        seed: this.seed,
        state: this.state,
        message_id: messageId ?? null,
        message: input,
      })
    );
    return withBytes(wasm, req, (ptr, len) =>
      readFfiJson<GuardVerdict>(
        wasm,
        wasm.mailmodel_online_evaluate(ptr, len, 0, 0)
      )
    );
  }

  /** Score raw `.eml` bytes using both the static `DMG4` model and learned user feedback. */
  scoreEml(
    rawEml: Uint8Array | ArrayBuffer | string,
    options?: EmlOptions,
    messageId?: string
  ): GuardVerdict {
    const wasm = ensureExports();
    const emlBytes = toBytes(rawEml);
    const req = encoder.encode(
      JSON.stringify({
        seed: this.seed,
        state: this.state,
        message_id: messageId ?? null,
        options: options ?? null,
      })
    );
    return withBytes(wasm, req, (rPtr, rLen) =>
      withBytes(wasm, emlBytes, (ePtr, eLen) =>
        readFfiJson<GuardVerdict>(
          wasm,
          wasm.mailmodel_online_evaluate(rPtr, rLen, ePtr, eLen)
        )
      )
    );
  }

  /** Record user feedback (`"spam"`, `"not_spam"`, `"allowed"`, or `null` to undo). */
  feedback(
    messageId: string,
    label: FeedbackLabel | null,
    message: MessageInput,
    nowDays = 20_818
  ): MailGuardState {
    const wasm = ensureExports();
    const req = encoder.encode(
      JSON.stringify({
        seed: this.seed,
        state: this.state,
        message_id: messageId,
        label,
        now_days: nowDays,
        message,
      })
    );
    this.state = withBytes(wasm, req, (ptr, len) =>
      readFfiJson<MailGuardState>(
        wasm,
        wasm.mailmodel_online_feedback(ptr, len, 0, 0)
      )
    );
    return this.state;
  }

  /** Commutatively and idempotently merge another replica's CRDT state into this learner. */
  merge(otherState: MailGuardState): MailGuardState {
    if (!this.state) {
      this.state = structuredClone(otherState);
      return this.state;
    }
    const wasm = ensureExports();
    const req = encoder.encode(
      JSON.stringify({ left: this.state, right: otherState })
    );
    this.state = withBytes(wasm, req, (ptr, len) =>
      readFfiJson<MailGuardState>(wasm, wasm.mailmodel_online_merge(ptr, len))
    );
    return this.state;
  }

  getState(): MailGuardState | null {
    return this.state;
  }

  toJSON(): MailGuardState | null {
    return this.state;
  }
}
