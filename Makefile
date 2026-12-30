PYTHON ?= $(if $(wildcard .venv/bin/python),$(CURDIR)/.venv/bin/python,python3)

.PHONY: build build-wasm build-native lint fix check-consistency test version

build-wasm:
	@node scripts/build_wasm.mjs

build-native:
	@cargo build --release -p mailmodel-ffi

build: build-wasm build-native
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

# Set the SDK version in all manifests: make version VERSION=X.Y.Z
version:
	@$(PYTHON) scripts/set_version.py $(VERSION)
