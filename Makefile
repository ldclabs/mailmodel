PYTHON ?= $(if $(wildcard .venv/bin/python),$(CURDIR)/.venv/bin/python,python3)

.PHONY: build build-wasm build-native lint fix check-consistency test version

build-wasm:
	@node scripts/build_wasm.mjs

build-native:
	@cargo build --release -p mailmodel-ffi
	@$(PYTHON) -c 'import json, pathlib, shutil, subprocess, sys; lib = "libmailmodel.dylib" if sys.platform == "darwin" else ("mailmodel.dll" if sys.platform == "win32" else "libmailmodel.so"); tdir = pathlib.Path(json.loads(subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1"], text=True))["target_directory"]); dst = pathlib.Path("python/mailmodel/src/mailmodel/_native"); dst.mkdir(parents=True, exist_ok=True); shutil.copy2(tdir / "release" / lib, dst / lib)'

build: build-native
	@pnpm -r build

lint:
	@cargo fmt --all -- --check
	@cargo clippy --all-targets --all-features -- -D warnings
	@$(PYTHON) scripts/check_consistency.py

fix:
	@cargo fmt --all

check-consistency:
	@$(PYTHON) scripts/check_consistency.py

test: build
	@$(PYTHON) scripts/check_consistency.py
	@cargo check -p mail_model --no-default-features
	@cargo test --workspace --all-features
	@pnpm -r test
	@$(PYTHON) -m unittest discover -s python/mailmodel/tests -v
	@$(PYTHON) scripts/check_sdk_parity.py

# Set the SDK version in all manifests: make version VERSION=X.Y.Z
version:
	@$(PYTHON) scripts/set_version.py $(VERSION)
