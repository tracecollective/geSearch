# Contributing to geSearch

Thank you for your interest in contributing to `geSearch`!

## Local Setup

Enable the repository's pre-commit hook (runs `gitleaks protect --staged` and `./scripts/check-public-hygiene.sh`) once after cloning:

```bash
git config core.hooksPath .githooks
```

## Verification Before Opening a PR

Run the full check suite locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./scripts/check-public-hygiene.sh
```

## Guidelines

- Keep the workspace pure Rust with zero runtime Python or external database dependencies.
- Never commit exported model weights (`*.racine`, `*.ractok`), index caches (`.gesearch/`, `*.hseg`), secrets, or hardcoded local paths.
- Add unit tests for new retrieval legs, CLI flags, or card formatting behavior.
