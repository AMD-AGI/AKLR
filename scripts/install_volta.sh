#!/usr/bin/env bash
# Install Volta (francois141/ptx_verifier), the prover the verify validator runs, into <prefix>/bin, built by a pinned
# Rust toolchain of its own under <prefix>, whatever cargo the image has. Shared by CI's GPU jobs and local runs; the
# pins live here alone. Put <prefix>/bin on PATH afterwards.
set -euo pipefail

prefix=${1:?usage: install_volta.sh <prefix>}
rev=886c9fd117cc2969a8a0709fd2f860dbf8d32f19
toolchain=1.100.0
mkdir -p "$prefix"
prefix=$(cd "$prefix" && pwd -P)
# Installed at this rev already: cargo's record, the one the verify report reads the commit from.
if grep -qs "^\"volta_cli [^\"]*#$rev)\"" "$prefix/.crates.toml" && [[ -x $prefix/bin/volta ]]; then
  echo "Volta at $rev already in $prefix/bin"
  exit 0
fi

export RUSTUP_HOME=$prefix/rustup CARGO_HOME=$prefix/cargo
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
  | sh -s -- -y -q --no-modify-path --profile minimal --default-toolchain "$toolchain"
CARGO_FEATURE_C_NO_TESTS=1 "$CARGO_HOME/bin/cargo" install -q --locked --root "$prefix" \
  --git https://github.com/francois141/ptx_verifier --rev "$rev" volta_cli
echo "Volta at $rev installed in $prefix/bin"
