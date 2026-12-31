# geSearch (`gesearch` / `gesearchd`)

**Pure-Rust, zero-LLM gestalt hybrid code & episodic memory search CLI and warm daemon.** *(Short for "gestalt search", `/ˈdʒiːˌsɜːrtʃ/`, rhyming with "research".)*

`geSearch` combines six retrieval signals—**BM25+**, **learned sparse (TAAT)**, **dense INT8 SIMD**, **IDF-gated exact symbol / `fsearch.sock` trigram grep**, **native 1-hop static import/call/test graph expansion (`cg_1hop`)**, and **two-tier Linkup Racine late-interaction MaxSim reranking (`--profile fast|accurate`)**—over zero-copy memory-mapped `.hseg` segments with hardware-accelerated **AVX-512 VNNI / AVX2 / NEON** kernels.

Built for both human developers and coding agents: no Python runtime, no external vector database, no LLM calls at index or query time, **sub-100 ms CPU reranking** (**~459× faster** in `fast` mode and **~86× faster** in `accurate` mode than a 149M cross-encoder on the same CPU—e.g., 14.9 ms / 78.9 ms p50 on x86_64 AVX-512), compact query-centered inline source cards (`--cards --token-budget`), and native episodic memory search (`--lane memory`).

---

## Highlights

- **Two-tier Linkup Racine CPU reranking (`--profile fast|accurate`):**
  - `--profile fast` *(default)*: 7-layer / 64-d `late-xs.racine` (33.6 MiB) — **~459× faster** than a 149M cross-encoder (GTE-ModernBERT INT8 ONNX) on the same CPU (14.9 ms p50 on x86_64 AVX-512), **0.432 MRR**.
  - `--profile accurate`: full 149M `linkup-racine-late` (`late.racine`, 284.4 MiB) — **~86.5× faster** than a 149M cross-encoder on the same CPU (78.9 ms p50 on x86_64 AVX-512), **0.455 MRR / 0.305 nDCG@5**, outperforming it on every ranking metric.
  - Symmetric **RRF-Blend** (`--rerank-mode rrf-blend`, default) fuses Stage-2 MaxSim rank with Stage-1 RRF (`k=60`) so exact lexical and symbol hits are never demoted; `--rerank-mode replace` is available opt-in.
- **Native 1-hop structural graph expansion (`cg_1hop`, on by default):** Extracts static import, call, and test edges at index time (`graph.json`) and expands top Stage-1 seed files along 1-hop neighbors with query-term BM25 verification. Disable anytime with `--no-expand-1hop`.
- **Token-budgeted inline source cards (`--cards --token-budget`):** Generous **80-line** default cards with `file:line` anchors, enclosing class/impl/function signatures, exported symbols, and query-centered windowing. Pass `--token-budget 3000` (or `300` for episodic memory) and `--no-omit-hints` to pack full function bodies cleanly.
- **Native episodic memory search (`--lane memory`):** First-class alias for `Lane::Trace` across `index`, `search`, `batch`, and `bm25`. Automatically classifies `.jsonl` files (chunked 1 episode per line) and `memory/*.md` Episode Cards (or an external `--memory-dir`) into the memory lane.
- **Warm `gesearchd` Unix-socket daemon:** Keeps INT8 Racine models and mmap'd `.hseg` segments resident in memory so CLI queries complete in milliseconds.

---

## 60-Second Quickstart

### 1. Install

**Prebuilt binaries (macOS Apple Silicon / Intel & Linux arm64 / x86_64, once GitHub Releases are published):**

```bash
curl -fsSL https://raw.githubusercontent.com/tracecollective/geSearch/main/install.sh | sh
```

**Install with Cargo (requires Rust 1.89+, `edition = "2024"`):**

```bash
# From a local checkout (installs `gesearch` and `gesearchd` to ~/.cargo/bin)
cargo install --path crates/gesearch-cli

# Or build locally without installing
cargo build --release
```

Binaries are emitted at `target/release/gesearch` and `target/release/gesearchd`. Supports macOS (Apple Silicon `aarch64` NEON + Intel `x86_64`) and Linux (`x86_64` AVX-512 VNNI / AVX2 + `aarch64` NEON).

### 2. Try lexical + structural search immediately (no models needed)

```bash
# Index a repository with BM25+ and 1-hop structural graph only
gesearch index /path/to/repo --no-sparse --no-dense --no-late

# Search with inline source cards (multi-word queries do not need quotes)
gesearch bm25 how does community detection cluster nodes \
  --index-dir /path/to/repo/.gesearch \
  --cards
```

### 3. Enable Linkup Racine neural hybrid search (`fast` / `accurate`)

Fetch and convert the Linkup Racine HuggingFace checkpoints directly in **Pure Rust** (zero Python required) into compact `.racine` / `.ractok` files under `~/.cache/gesearch/models`:

```bash
# Fetch default fast profile (sparse-xs, dense-xs, late-xs, tokenizer)
gesearch models fetch --profile fast

# Optionally fetch the full 149M accurate tier (or --profile all for both)
gesearch models fetch --profile accurate
```

`gesearch models fetch` honors `HF_ENDPOINT` and `HF_TOKEN` if set, accepts `--out-dir <dir>` to customize the destination, and skips already-converted files unless `--force` is passed.

Verify your SIMD backend and model weights with `doctor`:

```bash
# Verify default fast profile (late-xs.racine)
gesearch doctor

# Verify accurate profile (full 149M late.racine)
gesearch doctor --profile accurate
```

You can also point to a custom directory via `--models-dir` or `$GESEARCH_MODELS_DIR`. *(For developers verifying bit-for-bit exporter parity, `crates/racine-cpu/tools/export_racine.py` is kept as an optional reference script.)*

### 4. Index & search with full hybrid retrieval and `--cards`

```bash
# Index with default fast preset (late-xs.racine)
gesearch index /path/to/repo

# Or index with the accurate preset (full 149M linkup-racine-late)
gesearch index /path/to/repo --profile accurate

# Search with inline source cards
gesearch search how does community detection cluster nodes \
  --index-dir /path/to/repo/.gesearch \
  --cards

# Tight token budget for coding agents
gesearch search hub score ranking \
  --index-dir /path/to/repo/.gesearch \
  --token-budget 3000 \
  --no-omit-hints

# High-accuracy 149M Racine reranker
gesearch search hub score ranking \
  --index-dir /path/to/repo/.gesearch \
  --profile accurate \
  --cards
```

### 5. Episodic memory search (`--lane memory`)

Any `.jsonl` file or Markdown Episode Card under `memory/`, `memories/`, `traces/`, or `episodes/`—or an external directory passed via `--memory-dir`—is indexed into the memory lane:

```bash
# Index repo code + external Episode Cards directory
gesearch index /path/to/repo --memory-dir /path/to/episode-cards

# Or index only episodic memory traces
gesearch index /path/to/workspace --lane memory --memory-dir /path/to/episode-cards

# Retrieve compact Episode Cards inside a 300-token budget
gesearch search gateway retry storm backoff jitter \
  --index-dir /path/to/repo/.gesearch \
  --lane memory \
  --token-budget 300 \
  --no-omit-hints
```

### 6. Warm `gesearchd` daemon

```bash
# Start the warm daemon (or run `gesearch serve --index-dir ...`)
gesearchd --index-dir /path/to/repo/.gesearch --profile fast

# Queries automatically route through ~/.cache/gesearch/gesearchd.sock ($GESEARCH_SOCK)
gesearch search how does community detection cluster nodes --cards
```

---

## Workspace Architecture

| Crate | Role |
|---|---|
| `crates/gesearch-simd` | Runtime-dispatched INT8 dot product & MaxSim kernels (`avx512-vnni`, `avx2`, `neon`, scalar fallback) |
| `crates/gesearch-index` | Structural AST chunker with coalescing, 5-lane classifier (`code`, `test`, `docs`, `lab`, `trace`/`memory`), CAS diffing, flat-posting BM25+, static `cg_1hop` graph, `.hseg` mmap segments, and weighted RRF fusion |
| `crates/racine-cpu` | Pure-Rust INT8-G64 CPU inference engine for Linkup Racine (Sparse, Dense, Late) plus Pure-Rust `safetensors` → `.racine`/`.ractok` converter *(with `tools/export_racine.py` kept as an optional developer parity reference)* |
| `crates/gesearch-cli` (`gestalt-search`) | `gesearch` CLI (`models fetch`, `index`, `search`, `doctor`), `gesearchd` warm daemon, two-tier Racine presets, and `--cards` renderer |

---

## Reranker Benchmarks

Measured on **AMD Ryzen AI 9 HX 370** (12C / 24T, `avx512-vnni`, `--release`) across 100 multi-repository code-understanding queries (413 gold spans), fixed Stage-1 top-40 candidate pool (`BM25+ + Sparse-XS + Dense-XS + IDF-gated Exact + cg_1hop`), 80-line full-body cards with `--no-omit-hints`:

| Configuration | Preset | File-R@5 | File-R@10 | MRR | nDCG@5 | p50 total | Rerank p50 | Speedup vs ModernBERT |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stage-1 RRF (`--no-rerank`) | — | 0.2792 | 0.4553 | 0.3119 | 0.2237 | **7.51 ms** | 0.00 ms | 908× |
| `racine-late-xs` (`replace`) | `fast` + `replace` | 0.2882 | 0.3853 | 0.3879 | 0.2545 | **14.85 ms** | **5.68 ms** | **459×** |
| `racine-late-xs` (`rrf-blend`) | **`--profile fast` (default)** | 0.3068 | 0.4453 | 0.4324 | 0.2832 | **14.85 ms** | **5.68 ms** | **459×** |
| Full 149M `linkup-racine-late` (`rrf-blend`) | **`--profile accurate`** | **0.3287** | **0.4553** | **0.4546** | **0.3046** | **78.88 ms** | **73.06 ms** | **86.5×** |
| `gte-reranker-modernbert-base` INT8 ONNX | *(cross-encoder baseline)* | 0.2868 | 0.3862 | 0.4021 | 0.2682 | 6,820.88 ms | 6,814.84 ms | 1.0× |
| `ms-marco-MiniLM-L-6-v2` INT8 ONNX | *(cross-encoder baseline)* | 0.2082 | 0.3548 | 0.2924 | 0.1770 | 895.29 ms | 883.67 ms | 7.6× |

Both `fast` and `accurate` outperform CPU cross-encoders on **File-R@5, File-R@10, MRR, and nDCG@5** while running **86.5× to 459× faster**, because Racine pre-encodes chunks into mmap'd INT8 multi-vectors (`late.hseg`) so query time is a single short query forward pass plus sub-millisecond SIMD MaxSim.

---

## Credits

Neural sparse, dense, and late-interaction retrieval in `geSearch` is powered by the **Racine** model family by **Linkup** ([Linkup-Platform on Hugging Face](https://huggingface.co/Linkup-Platform)):

- `Linkup-Platform/linkup-racine-sparse-xs`
- `Linkup-Platform/linkup-racine-dense-xs`
- `Linkup-Platform/linkup-racine-late-xs` (`--profile fast`)
- `Linkup-Platform/linkup-racine-late` (`--profile accurate`)

---

## Development

Enable local pre-commit secret & hygiene hooks once after cloning:

```bash
git config core.hooksPath .githooks
```

Run formatting, lints, tests, and hygiene checks:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./scripts/check-public-hygiene.sh
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for more details.

## License

Licensed under the [MIT License](LICENSE).
