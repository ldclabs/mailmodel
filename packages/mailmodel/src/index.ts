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
  mailmodel_classify(ptr: number, len: number, raw: number, rawLen: number, isRaw: number): number;
  mailmodel_session_new(): number;
  mailmodel_session_free(handle: number): void;
  mailmodel_session_call(
    handle: number, reqPtr: number, reqLen: number, emlPtr: number, emlLen: number
  ): number;
}

export const VERDICT_VERSION = 1;
export const ENGINE_REV = 8;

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

/**
 * Encode a request. A string cut in the middle of an emoji ends in half a surrogate pair, which JSON can
 * write but UTF-8 cannot hold, so it becomes U+FFFD as it does in `TextEncoder`.
 */
function encodeJson(value: unknown, replacer?: (key: string, value: unknown) => unknown): Uint8Array {
  const json = JSON.stringify(value, replacer);
  return encoder.encode(
    json.includes("\\ud")
      ? json.replace(/\\(?:ud[89a-f][0-9a-f]{2}|[^])/g, (escape) =>
          escape.length === 6 ? "\ufffd" : escape
        )
      : json
  );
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
  const payload = encodeJson(input);
  return withBytes(wasm, payload, (ptr, len) =>
    readFfiJson<GuardVerdict>(wasm, wasm.mailmodel_score_json(ptr, len))
  );
}

/** Classify a structured email into one of the 6 Gmail-style inbox categories. */
export function classifyCategory(input: MessageInput): CategoryAssessment {
  const wasm = ensureExports();
  return withBytes(wasm, encodeJson(input), (ptr, len) =>
    readFfiJson<CategoryAssessment>(wasm, wasm.mailmodel_classify(ptr, len, 0, 0, 0))
  );
}

/** Score raw RFC 5322 `.eml` bytes (or string) with automatic `Authentication-Results` parsing. */
export function scoreEml(
  rawEml: Uint8Array | ArrayBuffer | string,
  options?: EmlOptions
): GuardVerdict {
  const wasm = ensureExports();
  const emlBytes = toBytes(rawEml);
  const optBytes = options
    ? encodeJson(options)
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
  const wasm = ensureExports();
  return withBytes(wasm, encodeJson(options ?? {}), (ptr, len) =>
    withBytes(wasm, toBytes(rawEml), (ep, el) =>
      readFfiJson<CategoryAssessment>(wasm, wasm.mailmodel_classify(ptr, len, ep, el, 1))
    )
  );
}

/** Sanitize email HTML in a single pass and extract visible text and structural facts. */
export function sanitizeHtml(
  html: string,
  allowRemoteImages = false
): SanitizedHtml {
  const wasm = ensureExports();
  const payload = encodeJson({ html, allow_remote_images: allowRemoteImages });
  return withBytes(wasm, payload, (ptr, len) =>
    readFfiJson<SanitizedHtml>(wasm, wasm.mailmodel_sanitize_html(ptr, len))
  );
}

type Contacts = Pick<EmlOptions,
  "knownCorrespondents" | "known_correspondents" | "trustedSenders" | "trusted_senders" |
  "trustedAuthservIds" | "trusted_authserv_ids"
>;
interface LearnerOptions extends Contacts {
  seed?: string;
  state?: MailGuardState | null;
}

// Retain the original WASM instance across initSync()/init() replacements.
const sessions = typeof FinalizationRegistry === "undefined" ? undefined :
  new FinalizationRegistry<{ wasm: WasmExports; handle: number }>(
    ({ wasm, handle }) => wasm.mailmodel_session_free(handle)
  );

function snapshotJson(_key: string, value: unknown): unknown {
  if (typeof value === "number" && !Number.isSafeInteger(value)) {
    throw new RangeError("Lossy legacy learner snapshot. Restore the original exact integer IDs as decimal strings.");
  }
  return value;
}

/** Reuse the Rust contact indices across a batch. Call close() when finished. */
export class Scorer {
  private readonly wasm: WasmExports;
  private handle: number;

  constructor(contacts: Contacts = {}, learner?: LearnerOptions) {
    this.wasm = ensureExports();
    this.handle = this.wasm.mailmodel_session_new();
    if (!this.handle) throw new Error("mailmodel session allocation failed");
    try {
      this.call({
        op: "init", options: contacts, seed: learner?.seed, state: learner?.state,
      }, undefined, true);
      sessions?.register(this, { wasm: this.wasm, handle: this.handle }, this);
    } catch (err) {
      this.close();
      throw err;
    }
  }

  close(): void {
    if (this.handle) {
      sessions?.unregister(this);
      this.wasm.mailmodel_session_free(this.handle);
      this.handle = 0;
    }
  }

  protected call<T>(input: object, raw: Uint8Array = new Uint8Array(0), snapshot = false): T {
    const req = encodeJson(input, snapshot ? snapshotJson : undefined);
    const wasm = this.wasm;
    if (!this.handle) throw new Error("mailmodel session is closed");
    return withBytes(wasm, req, (ptr, len) =>
      withBytes(wasm, raw, (ep, el) =>
        readFfiJson<T>(wasm, wasm.mailmodel_session_call(this.handle, ptr, len, ep, el))
      )
    );
  }

  score(input: MessageInput, messageId?: string): GuardVerdict {
    return this.call({ op: "score", message: input, message_id: messageId });
  }

  scoreEml(rawEml: Uint8Array | ArrayBuffer | string, options?: EmlOptions, messageId?: string): GuardVerdict {
    return this.call({ op: "eml", options, message_id: messageId }, toBytes(rawEml));
  }

  classifyCategory(input: MessageInput): CategoryAssessment {
    return this.call({ op: "classify", message: input });
  }

  classifyCategoryEml(
    rawEml: Uint8Array | ArrayBuffer | string,
    options?: EmlOptions
  ): CategoryAssessment {
    return this.call({ op: "classify_eml", options }, toBytes(rawEml));
  }
}

/** Persistent mailbox learner. Snapshot identifiers are lossless decimal strings. */
export class OnlineLearner extends Scorer {
  constructor({ seed = "mailmodel-default-seed", state, ...contacts }: LearnerOptions = {}) {
    super(contacts, { seed, state });
  }

  feedback(
    messageId: string, label: FeedbackLabel | null, message: MessageInput,
    nowDays = Math.floor(Date.now() / 86400000)
  ): MailGuardState {
    return this.call({ op: "feedback", message_id: messageId, label, message, now_days: nowDays });
  }

  /** Record a vote without exporting the snapshot. Useful for batches. */
  recordFeedback(
    messageId: string, label: FeedbackLabel | null, message: MessageInput,
    nowDays = Math.floor(Date.now() / 86400000)
  ): void {
    this.call({ op: "feedback", message_id: messageId, label, message, now_days: nowDays, skip_export: true });
  }

  merge(state: MailGuardState): MailGuardState {
    return this.call({ op: "merge", state }, undefined, true);
  }

  resetLearned(): void {
    this.call({ op: "reset", skip_export: true });
  }

  getState(): MailGuardState | null {
    return this.call({ op: "export" });
  }

  toJSON(): MailGuardState | null {
    return this.getState();
  }
}
