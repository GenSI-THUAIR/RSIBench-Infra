#!/usr/bin/env bash
# Apply the single-line CuTe 4.6 nvvm.fmax compatibility patch to the pinned Inkling SGLang image.
# Usage: bash open-setup.sh (runs inside an isolated container image build).
set -euo pipefail
cd /sgl-workspace/sglang
TARGET=python/sglang/kernels/ops/attention/flash_attn/cute/utils.py
POST_SHA=0b90f87e6311f739a0f133f43816640e919045f366d596e4354a4d8ad1bb3f65
if ! printf '%s  %s\n' "$POST_SHA" "$TARGET" | sha256sum -c - >/dev/null 2>&1; then
  printf '%s  %s\n' 9ca44a24082e440b13afa5c6f18fb00cfeddbf6f79d1e5cc5274eb9dc2543a78 "$TARGET" | sha256sum -c -
  printf '%s' 'LS0tIGEvcHl0aG9uL3NnbGFuZy9rZXJuZWxzL29wcy9hdHRlbnRpb24vZmxhc2hfYXR0bi9jdXRlL3V0aWxzLnB5CisrKyBiL3B5dGhvbi9zZ2xhbmcva2VybmVscy9vcHMvYXR0ZW50aW9uL2ZsYXNoX2F0dG4vY3V0ZS91dGlscy5weQpAQCAtMzc4LDcgKzM3OCw2IEBACiAgICAgICAgICMgT2xkIEFQSTogcmVxdWlyZXMgZXhwbGljaXQgcmVzdWx0IHR5cGUgYXMgZmlyc3QgcG9zaXRpb25hbCBhcmd1bWVudAogICAgICAgICByZXR1cm4gRmxvYXQzMigKICAgICAgICAgICAgIG52dm0uZm1heCgKLSAgICAgICAgICAgICAgICBULmYzMigpLAogICAgICAgICAgICAgICAgIEZsb2F0MzIoYSkuaXJfdmFsdWUobG9jPWxvYywgaXA9aXApLAogICAgICAgICAgICAgICAgIEZsb2F0MzIoYikuaXJfdmFsdWUobG9jPWxvYywgaXA9aXApLAogICAgICAgICAgICAgICAgIGM9RmxvYXQzMihjKS5pcl92YWx1ZShsb2M9bG9jLCBpcD1pcCkgaWYgYyBpcyBub3QgTm9uZSBlbHNlIE5vbmUsCg==' | base64 -d > /tmp/inkling-fa4-fmax.patch
  printf '%s  %s\n' c6e98a9d7ad5f771081d4c0e5074cc5c104a3b31af349b08de6e2f4151064537 /tmp/inkling-fa4-fmax.patch | sha256sum -c -
  git apply --check /tmp/inkling-fa4-fmax.patch
  git apply /tmp/inkling-fa4-fmax.patch
  rm -f /tmp/inkling-fa4-fmax.patch
  printf '%s  %s\n' "$POST_SHA" "$TARGET" | sha256sum -c -
fi
