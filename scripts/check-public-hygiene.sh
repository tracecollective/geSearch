#!/usr/bin/env bash
set -euo pipefail

# Verify repository hygiene before commits or public releases:
# - No hardcoded personal home directories or machine-specific paths
# - No internal thread/session identifiers
# - No accidentally tracked model weights, index segments, or .env files

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"

FAILED=0

check_pattern() {
  local label="$1"
  local pattern="$2"
  local matches
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    matches="$(git grep -nI -E "$pattern" -- . ':!scripts/check-public-hygiene.sh' || true)"
  else
    matches="$(grep -rnI -E "$pattern" --exclude-dir=target --exclude-dir=.git --exclude='check-public-hygiene.sh' . || true)"
  fi
  if [[ -n "$matches" ]]; then
    echo "FAIL [$label]:"
    echo "$matches"
    FAILED=1
  fi
}

check_pattern "Hardcoded home path" '(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/)'
check_pattern "Internal thread identifier" '\bthr_[a-zA-Z0-9]{6,}\b'
check_pattern "Private key header" 'BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY'

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  bad_files="$(git ls-files | grep -E '\.(racine|ractok|safetensors|onnx|hseg|sock)$|^\.env(\.|$)' || true)"
  if [[ -n "$bad_files" ]]; then
    echo "FAIL [Tracked binary weights, index artifacts, or .env files]:"
    echo "$bad_files"
    FAILED=1
  fi
fi

if [[ "$FAILED" -ne 0 ]]; then
  echo "Public hygiene check FAILED."
  exit 1
fi

echo "Public hygiene check passed."
