#!/usr/bin/env bash
# install.sh — tt-model-manager v6 bare-metal installer for NemoChonk-Nano-95B-A7B-Preview (QuietBox 2)
# Invoked by `tt-model pull` as:
#   bash "$HERE/install.sh" "$HERE/venv"
#
# runtime/tt-lab is a self-contained bare-metal C++20 binary with 32 embedded Blackhole RISC-V
# firmware ELFs and a bundled glibc/libstdc++ loader — zero Python, PyTorch, TT-Metal, SFPI,
# or Docker runtime dependencies are required.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${1:-$HERE/venv}"

# 1. Verify binary, runtime loader, and bundled artifact integrity
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$HERE" && sha256sum -c SHA256SUMS)
elif command -v shasum >/dev/null 2>&1; then
  (cd "$HERE" && shasum -a 256 -c SHA256SUMS)
else
  echo "install.sh: warning: sha256sum/shasum not found; skipping checksum verification" >&2
fi

chmod +x "$HERE/runtime/tt-lab" "$HERE/runtime/ld-linux-x86-64.so.2" "$HERE/run.sh"

# 2. Host sanity checks
OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" == "Linux" && "$ARCH" != "x86_64" ]]; then
  echo "install.sh: error: runtime/tt-lab requires Linux x86_64 (detected $OS $ARCH)" >&2
  exit 1
fi
if [[ "$OS" == "Linux" && ! -e /dev/tenstorrent/0 ]]; then
  echo "install.sh: warning: /dev/tenstorrent/0 not found — QuietBox 2 (4x Blackhole p300c, KMD >= 2.11.0) is required to serve" >&2
fi

# 3. Populate lightweight $VENV marker directory (tt-model checks $VENV exists to detect installed state).
mkdir -p "$VENV/bin"
cat > "$VENV/bare-metal.txt" <<EOF
bare-metal
engine=tt-lab (nc-serve)
engine_commit=13670b43a59d1d5b672bd894b5045c12e04c030a
runtime=bundled-glibc
EOF

echo "install.sh: nemochonk-nano-95b-a7b-preview v6 bare-metal bundle ready at $HERE (source in $HERE/extra_code/nemochonk_nano_95b_regen)" >&2
