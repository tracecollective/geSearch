#!/bin/sh
# geSearch (gesearch + gesearchd) installer for macOS and Linux (arm64 / x86_64).
# Usage (once GitHub Releases are published):
#   curl -fsSL https://raw.githubusercontent.com/tracecollective/geSearch/main/install.sh | sh
# Optional environment variables:
#   GESEARCH_REPO=tracecollective/geSearch  (override GitHub repo slug)
#   GESEARCH_VERSION=v0.1.0                 (default: latest GitHub Release)
#   GESEARCH_INSTALL_DIR=~/.local/bin
set -eu

REPO="${GESEARCH_REPO:-tracecollective/geSearch}"
ARCHIVE_PREFIX="gesearch"
BINS="gesearch gesearchd"
INSTALL_DIR="${GESEARCH_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${GESEARCH_VERSION:-latest}"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'error: required command `%s` not found\n' "$1" >&2
    exit 1
  fi
}

need_cmd curl
need_cmd tar
need_cmd mktemp

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}" in
  Darwin)
    case "${ARCH}" in
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      x86_64|amd64)  TARGET="x86_64-apple-darwin" ;;
      *)
        printf 'error: unsupported macOS architecture: %s\n' "${ARCH}" >&2
        exit 1
        ;;
    esac
    ;;
  Linux)
    case "${ARCH}" in
      aarch64|arm64) TARGET="aarch64-unknown-linux-gnu" ;;
      x86_64|amd64)  TARGET="x86_64-unknown-linux-gnu" ;;
      *)
        printf 'error: unsupported Linux architecture: %s\n' "${ARCH}" >&2
        exit 1
        ;;
    esac
    ;;
  *)
    printf 'error: unsupported operating system: %s (macOS and Linux are supported)\n' "${OS}" >&2
    exit 1
    ;;
esac

if [ "${VERSION}" = "latest" ]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
  TAG="$(curl -fsSL "${API_URL}" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "${TAG}" ]; then
    printf 'error: could not resolve latest release tag from %s\n' "${API_URL}" >&2
    exit 1
  fi
else
  case "${VERSION}" in
    v*) TAG="${VERSION}" ;;
    *)  TAG="v${VERSION}" ;;
  esac
fi

ARCHIVE="${ARCHIVE_PREFIX}-${TAG}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
SUMS_URL="${BASE_URL}/SHA256SUMS.txt"

TMPDIR_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "${TMPDIR_WORK}"
}
trap cleanup EXIT INT TERM

printf 'Downloading geSearch (%s)...\n' "${TAG} / ${TARGET}"
curl -fsSL "${ARCHIVE_URL}" -o "${TMPDIR_WORK}/${ARCHIVE}"
curl -fsSL "${SUMS_URL}" -o "${TMPDIR_WORK}/SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v f="${ARCHIVE}" '$2 == f { print $1 }' "${TMPDIR_WORK}/SHA256SUMS.txt")"
if [ -z "${EXPECTED_SHA}" ]; then
  printf 'error: %s not found in SHA256SUMS.txt\n' "${ARCHIVE}" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMPDIR_WORK}/${ARCHIVE}" | awk '{ print $1 }')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMPDIR_WORK}/${ARCHIVE}" | awk '{ print $1 }')"
else
  printf 'error: neither sha256sum nor shasum found to verify archive integrity\n' >&2
  exit 1
fi

if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
  printf 'error: SHA-256 mismatch for %s\n  expected: %s\n  actual:   %s\n' \
    "${ARCHIVE}" "${EXPECTED_SHA}" "${ACTUAL_SHA}" >&2
  exit 1
fi

tar -xzf "${TMPDIR_WORK}/${ARCHIVE}" -C "${TMPDIR_WORK}"
mkdir -p "${INSTALL_DIR}"

for bin in ${BINS}; do
  if [ ! -f "${TMPDIR_WORK}/${bin}" ]; then
    printf 'error: expected binary `%s` not found in %s\n' "${bin}" "${ARCHIVE}" >&2
    exit 1
  fi
  cp "${TMPDIR_WORK}/${bin}" "${INSTALL_DIR}/${bin}.tmp.$$"
  chmod 0755 "${INSTALL_DIR}/${bin}.tmp.$$"
  mv "${INSTALL_DIR}/${bin}.tmp.$$" "${INSTALL_DIR}/${bin}"
done

printf '\nInstalled gesearch and gesearchd %s to %s (SHA-256 verified).\n\n' \
  "${TAG}" "${INSTALL_DIR}"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    printf 'Add %s to your PATH:\n  export PATH="%s:$PATH"\n\n' "${INSTALL_DIR}" "${INSTALL_DIR}"
    ;;
esac

printf 'Next steps:\n'
printf '  1. Check SIMD backend & model status: gesearch doctor\n'
printf '  2. Try zero-model lexical search:     gesearch index /path/to/repo --no-sparse --no-dense --no-late\n'
printf '  3. Optional Racine neural weights:    export to ~/.cache/gesearch/models (or set GESEARCH_MODELS_DIR)\n'
