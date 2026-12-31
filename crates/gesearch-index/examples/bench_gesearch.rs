//! End-to-end benchmark of `gesearch-index` + `gesearch-simd`:
//! writes mmap'd `.hseg` files (`sparse.hseg`, `dense.hseg`, `late_64.hseg`, `late_128.hseg`),
//! cold-opens them via `mmap`, and benchmarks full hybrid retrieval + RRF + MaxSim reranking.

use std::time::Instant;

use gesearch_index::{
    DenseScratch, DenseSegmentReader, DenseSegmentWriter, Lane, LaneMask, LateScratch,
    LateSegmentReader, LateSegmentWriter, LegInput, MultiVec, SparseScratch, SparseSegmentReader,
    SparseSegmentWriter, SparseVec, active_backend, rrf_fuse,
};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== gesearch-index + gesearch-simd End-to-End Benchmark ===");
    println!("Active SIMD backend: {}\n", active_backend().as_str());

    let dir = std::env::temp_dir().join(format!("gesearch_bench_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;

    let n_docs = 10_000usize;
    let vocab = 50_370usize;
    let dense_dim = 256usize;
    let mut rng = Rng(0xC0DE_CAFE);

    // 1. Build synthetic sparse (80 nnz/doc, Zipfian) + dense (256-d)
    let lanes: Vec<u8> = (0..n_docs).map(|i| (i % 4) as u8).collect();
    let mut sp_docs = Vec::with_capacity(n_docs);
    for _ in 0..n_docs {
        let mut indices = Vec::with_capacity(80);
        let mut weights = Vec::with_capacity(80);
        for _ in 0..80 {
            let u = rng.next_f32();
            let t = ((u * u * u) * (vocab as f32)) as u32;
            let t = t.min((vocab - 1) as u32);
            if !indices.contains(&t) {
                indices.push(t);
                weights.push(rng.next_f32() * 3.0 + 0.05);
            }
        }
        sp_docs.push(SparseVec { indices, weights });
    }
    let mut dense_rows = vec![0.0f32; n_docs * dense_dim];
    for i in 0..n_docs {
        let sl = &mut dense_rows[i * dense_dim..(i + 1) * dense_dim];
        for v in sl.iter_mut() {
            *v = rng.next_f32() * 2.0 - 1.0;
        }
        gesearch_simd::l2_normalize_in_place(sl);
    }

    let sp_path = dir.join("sparse.hseg");
    let dn_path = dir.join("dense.hseg");
    let t_w0 = Instant::now();
    SparseSegmentWriter::write(&sp_path, vocab, &sp_docs, &lanes)?;
    let dt_sp_w = t_w0.elapsed().as_secs_f64() * 1000.0;
    let t_w1 = Instant::now();
    DenseSegmentWriter::write(&dn_path, dense_dim, &dense_rows, &lanes)?;
    let dt_dn_w = t_w1.elapsed().as_secs_f64() * 1000.0;

    // Cold mmap open
    let t_o0 = Instant::now();
    let sp_reader = SparseSegmentReader::open(&sp_path)?;
    let dn_reader = DenseSegmentReader::open(&dn_path)?;
    let dt_open = t_o0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Index N={n_docs} chunks: write sparse={dt_sp_w:.1} ms ({:.1} MB), dense={dt_dn_w:.1} ms ({:.1} MB), cold mmap open={dt_open:.3} ms",
        std::fs::metadata(&sp_path)?.len() as f64 / 1e6,
        std::fs::metadata(&dn_path)?.len() as f64 / 1e6,
    );

    // 2. Benchmark sparse TAAT + dense VNNI + RRF fusion
    let mut sp_scratch = SparseScratch::default();
    let mut dn_scratch = DenseScratch::default();
    let sp_q = SparseVec {
        indices: (0..20).map(|i| (i * 13 + 5) as u32).collect(),
        weights: vec![1.0; 20],
    };
    let dn_q = &dense_rows[0..dense_dim];
    let code_test = LaneMask::from_lanes(&[Lane::Code, Lane::Test]);

    let iters = 200;
    let t0 = Instant::now();
    let mut last_cands = Vec::new();
    for _ in 0..iters {
        let s_hits = sp_reader.search_taat(&sp_q, 100, LaneMask::ALL, &mut sp_scratch);
        let d_hits = dn_reader.search_top_k(dn_q, 100, LaneMask::ALL, &mut dn_scratch);
        let fused = rrf_fuse(
            &[
                LegInput {
                    name: "sparse",
                    weight: 1.0,
                    hits: &s_hits,
                },
                LegInput {
                    name: "dense",
                    weight: 1.0,
                    hits: &d_hits,
                },
            ],
            60.0,
            40,
        );
        last_cands = fused.iter().map(|h| h.doc_id).collect();
    }
    let dt_stage1 = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t_f = Instant::now();
    for _ in 0..iters {
        let _ = sp_reader.search_taat(&sp_q, 100, code_test, &mut sp_scratch);
        let _ = dn_reader.search_top_k(dn_q, 100, code_test, &mut dn_scratch);
    }
    let dt_stage1_scoped = t_f.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    println!(
        "Stage-1 (Sparse TAAT + Dense VNNI + RRF top-40, N={n_docs}): all={dt_stage1:.3} ms | code+test lane={dt_stage1_scoped:.3} ms"
    );

    // 3. Benchmark Late-Interaction MaxSim (64-d Racine-Late-XS and 128-d Racine-Late)
    for ldim in [64usize, 128usize] {
        let l_path = dir.join(format!("late_{ldim}.hseg"));
        let n_late = 200usize;
        let mut ldocs = Vec::with_capacity(n_late);
        for _ in 0..n_late {
            let mut data = vec![0.0f32; 256 * ldim];
            for t in 0..256 {
                let sl = &mut data[t * ldim..(t + 1) * ldim];
                for v in sl.iter_mut() {
                    *v = rng.next_f32() * 2.0 - 1.0;
                }
                gesearch_simd::l2_normalize_in_place(sl);
            }
            ldocs.push(MultiVec { dim: ldim, data });
        }
        LateSegmentWriter::write(&l_path, ldim, &ldocs)?;
        let lreader = LateSegmentReader::open(&l_path)?;
        let qmv = MultiVec {
            dim: ldim,
            data: ldocs[0].data[0..32 * ldim].to_vec(),
        };
        let cands: Vec<u32> = last_cands.iter().map(|&id| id % (n_late as u32)).collect();
        let mut lscratch = LateScratch::default();
        let t_l = Instant::now();
        for _ in 0..100 {
            let _ = lreader.rerank_maxsim(&qmv, &cands, &mut lscratch);
        }
        let dt_late = t_l.elapsed().as_secs_f64() * 1000.0 / 100.0;
        println!(
            "Stage-2 MaxSim top-40 (32 q toks x 256 doc toks x {ldim}-d mmap VNNI): {dt_late:.3} ms"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
