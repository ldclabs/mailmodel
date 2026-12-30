import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIST_DIR = path.join(ROOT, "packages/mailmodel/dist");
const OUT_WASM = path.join(DIST_DIR, "mailmodel.wasm");

execFileSync(
  "cargo",
  [
    "build",
    "--release",
    "--target",
    "wasm32-unknown-unknown",
    "-p",
    "mailmodel-ffi",
  ],
  {
    cwd: ROOT,
    stdio: "inherit",
    env: { ...process.env, CARGO_PROFILE_RELEASE_OPT_LEVEL: "s" },
  }
);

const metaJson = execFileSync(
  "cargo",
  ["metadata", "--no-deps", "--format-version", "1"],
  { cwd: ROOT, encoding: "utf8" }
);
const targetDir = JSON.parse(metaJson).target_directory;
const builtWasm = path.join(
  targetDir,
  "wasm32-unknown-unknown/release/mailmodel.wasm"
);

fs.mkdirSync(DIST_DIR, { recursive: true });
fs.copyFileSync(builtWasm, OUT_WASM);
const sizeKiB = (fs.statSync(OUT_WASM).size / 1024).toFixed(1);
console.log(`Copied mailmodel.wasm (${sizeKiB} KiB) -> ${OUT_WASM}`);
