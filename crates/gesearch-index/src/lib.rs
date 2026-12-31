//! Pure-Rust high-performance hybrid search index (`gesearch-index`).
//!
//! Zero-LLM lexical (BM25+), learned sparse (TAAT), dense INT8 VNNI, and
//! late-interaction MaxSim segments with pluggable encoder traits.

pub mod bm25;
pub mod cas;
pub mod chunker;
pub mod fsearch_bridge;
pub mod fusion;
pub mod graph;
pub mod hseg;
pub mod traits;

pub use bm25::{Bm25Index, Bm25Scratch, code_tokenize};
pub use cas::{CasDiff, ChunkHash, chunk_content_hash, diff_chunks};
pub use chunker::{
    ChunkUnit, chunk_text, classify_relpath, walk_eligible_files, walk_memory_files,
};
pub use fusion::{
    LegInput, apply_prior_multiplier, cap_per_file, is_low_priority_aux_path,
    path_prior_multiplier, rrf_fuse,
};
pub use gesearch_simd::{SimdBackend, active_backend};
pub use graph::{FileStructure, StructuralGraph, extract_file_structure};
pub use hseg::{
    DenseScratch, DenseSegmentReader, DenseSegmentWriter, HsegError, LateScratch,
    LateSegmentReader, LateSegmentWriter, SPARSE_SEGMENT_DOCS, SparseScratch, SparseSegmentReader,
    SparseSegmentWriter,
};
pub use traits::{
    ChunkMeta, DenseEncoder, FusedHit, Lane, LaneMask, LateEncoder, MultiVec, ScoredDoc,
    SparseEncoder, SparseVec,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
        }
    }

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("gesearch_test_{}_{}", std::process::id(), name))
    }

    #[test]
    fn sparse_hseg_roundtrip_exact_and_lane_filter() {
        let path = temp_path("sparse.hseg");
        let vocab = 1024;
        let docs = vec![
            SparseVec {
                indices: vec![3, 10, 42],
                weights: vec![1.0, 2.5, 0.5],
            },
            SparseVec {
                indices: vec![10, 99],
                weights: vec![3.0, 1.0],
            },
            SparseVec {
                indices: vec![3, 42, 99],
                weights: vec![0.2, 4.0, 2.0],
            },
        ];
        let lanes = vec![Lane::Code as u8, Lane::Test as u8, Lane::Docs as u8];
        SparseSegmentWriter::write(&path, vocab, &docs, &lanes).expect("write sparse");
        let reader = SparseSegmentReader::open(&path).expect("open sparse");
        assert_eq!(reader.n_docs(), 3);
        assert_eq!(reader.vocab_size(), vocab);

        let q = SparseVec {
            indices: vec![10, 42],
            weights: vec![1.0, 2.0],
        };
        let mut scratch = SparseScratch::default();
        let hits = reader.search_taat(&q, 10, LaneMask::ALL, &mut scratch);
        // Expected dot products:
        // doc 2: 2.0 * 4.0 = 8.0
        // doc 0: 1.0 * 2.5 + 2.0 * 0.5 = 3.5
        // doc 1: 1.0 * 3.0 = 3.0
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].doc_id, 2);
        assert_eq!(hits[1].doc_id, 0);
        assert_eq!(hits[2].doc_id, 1);
        assert!((hits[0].score - 8.0).abs() < 0.05);
        assert!((hits[1].score - 3.5).abs() < 0.05);
        assert!((hits[2].score - 3.0).abs() < 0.05);

        // Lane filter: code + test only (excludes doc 2 = Docs)
        let code_test = LaneMask::from_lanes(&[Lane::Code, Lane::Test]);
        let filtered = reader.search_taat(&q, 10, code_test, &mut scratch);
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].doc_id, 0);
        assert_eq!(filtered[1].doc_id, 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sparse_hseg_multi_segment_over_65536() {
        let path = temp_path("sparse_multi.hseg");
        let n_docs = SPARSE_SEGMENT_DOCS + 17;
        let vocab = 64;
        let mut docs = vec![SparseVec::default(); n_docs];
        let lanes = vec![Lane::Code as u8; n_docs];
        docs[5] = SparseVec {
            indices: vec![7],
            weights: vec![1.5],
        };
        docs[SPARSE_SEGMENT_DOCS + 10] = SparseVec {
            indices: vec![7],
            weights: vec![3.0],
        };
        SparseSegmentWriter::write(&path, vocab, &docs, &lanes).expect("write multi");
        let reader = SparseSegmentReader::open(&path).expect("open multi");
        assert_eq!(reader.n_segments(), 2);

        let q = SparseVec {
            indices: vec![7],
            weights: vec![1.0],
        };
        let mut scratch = SparseScratch::default();
        let hits = reader.search_taat(&q, 5, LaneMask::ALL, &mut scratch);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].doc_id, (SPARSE_SEGMENT_DOCS + 10) as u32);
        assert_eq!(hits[1].doc_id, 5);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dense_and_late_hseg_roundtrip_64d_and_128d() {
        let d_path = temp_path("dense.hseg");
        let dim = 256;
        let n_docs = 64;
        let mut rng = Rng(0x5555_AAAA);
        let mut rows = vec![0.0f32; n_docs * dim];
        for i in 0..n_docs {
            let sl = &mut rows[i * dim..(i + 1) * dim];
            for v in sl.iter_mut() {
                *v = rng.next_f32() * 2.0 - 1.0;
            }
            gesearch_simd::l2_normalize_in_place(sl);
        }
        let lanes = vec![Lane::Code as u8; n_docs];
        DenseSegmentWriter::write(&d_path, dim, &rows, &lanes).expect("write dense");
        let reader = DenseSegmentReader::open(&d_path).expect("open dense");

        // Query identical to doc 17 -> doc 17 must be rank #1 with cosine ~ 1.0
        let q = &rows[17 * dim..18 * dim];
        let mut scratch = DenseScratch::default();
        let hits = reader.search_top_k(q, 5, LaneMask::ALL, &mut scratch);
        assert_eq!(hits[0].doc_id, 17);
        assert!((hits[0].score - 1.0).abs() < 0.02);
        let _ = std::fs::remove_file(&d_path);

        // Late-interaction 64-d and 128-d roundtrip
        for ldim in [64usize, 128usize] {
            let l_path = temp_path(&format!("late_{ldim}.hseg"));
            let mut mvecs = Vec::with_capacity(12);
            for _ in 0..12 {
                let mut data = vec![0.0f32; 24 * ldim];
                for t in 0..24 {
                    let sl = &mut data[t * ldim..(t + 1) * ldim];
                    for v in sl.iter_mut() {
                        *v = rng.next_f32() * 2.0 - 1.0;
                    }
                    gesearch_simd::l2_normalize_in_place(sl);
                }
                mvecs.push(MultiVec { dim: ldim, data });
            }
            LateSegmentWriter::write(&l_path, ldim, &mvecs).expect("write late");
            let lreader = LateSegmentReader::open(&l_path).expect("open late");
            let cands: Vec<u32> = (0..12).collect();
            let mut lscratch = LateScratch::default();
            // Query identical to doc 5's first 8 tokens -> doc 5 must be rank #1
            let qmv = MultiVec {
                dim: ldim,
                data: mvecs[5].data[0..8 * ldim].to_vec(),
            };
            let ranked = lreader.rerank_maxsim(&qmv, &cands, &mut lscratch);
            assert_eq!(ranked[0].doc_id, 5);
            assert!((ranked[0].score - 8.0).abs() < 0.08);
            let _ = std::fs::remove_file(&l_path);
        }
    }

    #[test]
    fn bm25_cas_and_rrf_provenance() {
        let docs = [
            "fn parse_hybrid_query(input: &str) -> HybridQuery { ... }",
            "def rerank_maxsim(query_vecs, doc_vecs): return score",
            "struct SparseSegmentReader { mmap: Mmap }",
        ];
        let lanes = [Lane::Code as u8; 3];
        let bm = Bm25Index::build(&docs, &lanes);
        let mut sc = Bm25Scratch::default();
        let bm_hits = bm.search("HybridQuery sparse", 5, LaneMask::ALL, &mut sc);
        assert!(!bm_hits.is_empty());
        assert_eq!(bm_hits[0].doc_id, 0);

        let sp_hits = vec![
            ScoredDoc {
                doc_id: 2,
                score: 9.0,
            },
            ScoredDoc {
                doc_id: 0,
                score: 4.0,
            },
        ];
        let fused = rrf_fuse(
            &[
                LegInput {
                    name: "bm25",
                    weight: 1.0,
                    hits: &bm_hits,
                },
                LegInput {
                    name: "sparse",
                    weight: 1.2,
                    hits: &sp_hits,
                },
            ],
            60.0,
            5,
        );
        assert_eq!(fused[0].doc_id, 2);
        assert_eq!(fused[0].why.get("sparse"), Some(&1));
        assert_eq!(fused[0].why.get("bm25"), Some(&2));
        assert_eq!(fused[1].doc_id, 0);
        assert_eq!(fused[1].why.get("bm25"), Some(&1));
        assert_eq!(fused[1].why.get("sparse"), Some(&2));

        // CAS diff
        let h0 = chunk_content_hash("a.rs", "f", "", docs[0]);
        let h1 = chunk_content_hash("b.py", "g", "", docs[1]);
        let mut existing = HashMap::new();
        existing.insert(h0, 42u32);
        let diff = diff_chunks(&[h0, h1], &existing);
        assert_eq!(diff.reused, vec![(0, 42)]);
        assert_eq!(diff.dirty, vec![1]);
    }

    #[test]
    fn ast_chunk_coalescing_merges_tiny_functions_and_preserves_symbols() {
        let mut src = String::new();
        for i in 0..8 {
            src.push_str(&format!("def helper_{i}(x):\n"));
            for j in 0..8 {
                src.push_str(&format!("    v_{j} = x + {j}\n"));
            }
            src.push_str("    return v_0\n\n");
        }
        // 8 functions * 11 lines = 88 lines -> should coalesce into 1 AST block (<= 90 lines)
        let chunks = chunk_text("pkg/helpers.py", Lane::Code, "python", &src);
        assert_eq!(
            chunks.len(),
            1,
            "expected 8 tiny functions to coalesce into 1 block"
        );
        assert!(chunks[0].meta.symbol.contains("helper_0"));
        assert!(chunks[0].meta.symbol.contains("helper_7"));
        assert!(chunks[0].embed_text.contains("symbols: helper_0"));
    }

    #[test]
    fn implementation_over_test_mock_prior_respects_lane_override() {
        let all = LaneMask::ALL;
        let test_only = LaneMask::parse("test");

        assert_eq!(path_prior_multiplier("src/engine.rs", Lane::Code, all), 1.0);
        assert!(path_prior_multiplier("tests/test_engine.py", Lane::Test, all) < 1.0);
        assert!(path_prior_multiplier("src/__mocks__/client.ts", Lane::Code, all) < 1.0);
        assert!(path_prior_multiplier("src/i18n/en.ts", Lane::Code, all) < 1.0);
        assert!(path_prior_multiplier("src/fixtures/sample.py", Lane::Code, all) < 1.0);

        // Explicit --lane test disables the down-weight
        assert_eq!(
            path_prior_multiplier("tests/test_engine.py", Lane::Test, test_only),
            1.0
        );
    }

    #[test]
    fn extract_identifiers_filters_extensions_and_generics() {
        let idents = fsearch_bridge::extract_identifiers(
            "Where does session.json or service.json load agents.defaults in main init test 1.2.3 via FeedbackMetric and run_exact_leg?",
        );
        assert!(idents.contains(&"FeedbackMetric".to_string()));
        assert!(idents.contains(&"run_exact_leg".to_string()));
        assert!(!idents.iter().any(|s| s.contains("json")));
        assert!(!idents.iter().any(|s| s.contains("defaults")));
        assert!(
            !idents
                .iter()
                .any(|s| s == "main" || s == "init" || s == "test")
        );
        assert!(!idents.iter().any(|s| s == "1.2.3"));

        // Strong code-like stem of a filename is preserved without its extension
        let stem_idents =
            fsearch_bridge::extract_identifiers("Check fsearch_bridge.rs and app.ChainRunner");
        assert!(stem_idents.contains(&"fsearch_bridge".to_string()));
        assert!(stem_idents.contains(&"app.ChainRunner".to_string()));
    }

    #[test]
    fn structural_graph_cg1hop_and_impl_to_tests() {
        let a = extract_file_structure(
            "pkg/alpha.py",
            Lane::Code,
            "python",
            "from pkg.beta import compute_widget\ndef run_alpha():\n    return compute_widget()\n",
        );
        let b = extract_file_structure(
            "pkg/beta.py",
            Lane::Code,
            "python",
            "def compute_widget():\n    return 42\n",
        );
        let t = extract_file_structure(
            "tests/test_alpha.py",
            Lane::Test,
            "python",
            "from pkg.alpha import run_alpha\ndef test_run():\n    assert run_alpha() == 42\n",
        );
        let g = StructuralGraph::build(&[a, b, t]);
        let nbs = g.expand_cg_1hop(&["pkg/alpha.py".to_string()], 10, true);
        assert!(
            nbs.iter().any(|(p, _)| p == "pkg/beta.py"),
            "expected pkg/beta.py as 1-hop neighbor: {nbs:?}"
        );
        let tests = g.expand_impl_to_tests(&["pkg/alpha.py".to_string()], 5, true);
        assert!(
            tests.iter().any(|(p, _)| p == "tests/test_alpha.py"),
            "expected tests/test_alpha.py as witness test: {tests:?}"
        );

        // JSON persistence roundtrip
        let path = temp_path("graph.json");
        g.save_json(&path).expect("save graph");
        let loaded = StructuralGraph::load_json(&path).expect("load graph");
        assert_eq!(loaded.neighbors.len(), g.neighbors.len());
        assert_eq!(loaded.impl_to_tests.len(), g.impl_to_tests.len());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bm25_score_subset_verifies_distinct_term_count() {
        let docs = [
            "def gepa_feedback_metric(gold, pred): return feedback_score",
            "def unrelated_helper(): return 1",
            "def partial_metric(): return 2",
        ];
        let lanes = [Lane::Code as u8; 3];
        let bm = Bm25Index::build(&docs, &lanes);
        let scores = bm.score_subset("gepa feedback metric", &[0, 1, 2], LaneMask::ALL);
        let d0 = scores
            .iter()
            .find(|&&(id, _, _)| id == 0)
            .expect("doc 0 should match");
        assert!(
            d0.2 >= 3,
            "expected >=3 distinct matched terms, got {}",
            d0.2
        );
        assert!(!scores.iter().any(|&(id, _, _)| id == 1));
        let d2 = scores
            .iter()
            .find(|&&(id, _, _)| id == 2)
            .expect("doc 2 should match");
        assert_eq!(d2.2, 1);
    }
}
