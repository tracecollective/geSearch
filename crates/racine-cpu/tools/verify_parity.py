#!/usr/bin/env python3
"""Verify 100% tokenizer parity and numerical parity of `racine-cpu` (both F32 and INT8-G64 VNNI)
against PyTorch `SparseEncoder`, `SentenceTransformer`, and `MultiVectorEncoder`.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import MultiVectorEncoder, SentenceTransformer, SparseEncoder
from transformers import AutoTokenizer

HF_CACHE = Path.home() / ".cache/huggingface/hub"
MODELS = {
    "sparse": sorted((HF_CACHE / "models--Linkup-Platform--linkup-racine-sparse-xs/snapshots").iterdir())[-1],
    "dense": sorted((HF_CACHE / "models--Linkup-Platform--linkup-racine-dense-xs/snapshots").iterdir())[-1],
    "late": sorted((HF_CACHE / "models--Linkup-Platform--linkup-racine-late-xs/snapshots").iterdir())[-1],
}

QUERIES = [
    "how does incremental rebuild handle manifest consistency",
    "The Colours of the Running dogs aren't 1,000 sooooo e-mail state-of-the-art “Café” — organisations' Analysed it's.",
    "def foo_bar(x: int) -> float: return x * 3.14159",
    "where are duplicate nodes merged in graphify/dedup.py",
    "no not never can't won't shan't students' classes' co-op re-entry x-ray",
    "AVX-512 VNNI INT8 group-64 quantization scaling",
]

DOCUMENTS = [
    "def merge_duplicate_nodes(graph, threshold=0.95):\n    '''Deduplicate semantically identical nodes and update manifest.'''\n    seen = {}\n    for node in graph.nodes:\n        key = normalize_name(node.label)\n        if key in seen:\n            graph.merge(seen[key], node)\n        else:\n            seen[key] = node\n    return graph\n",
    "The Colours of the Running dogs aren't 1,000 sooooo e-mail state-of-the-art “Café” — organisations' Analysed it's.",
    "pub fn incremental_rebuild(manifest: &mut Manifest, changed_files: &[PathBuf]) -> Result<Stats> {\n    // Re-parse only changed AST chunks and verify BLAKE3 content hashes\n    let mut updated = 0;\n    for path in changed_files {\n        if !manifest.is_fresh(path)? {\n            manifest.reindex_file(path)?;\n            updated += 1;\n        }\n    }\n    Ok(Stats { updated })\n}\n",
    "A short document with _ underscores _ and 1,000,000 numbers and non-ASCII naïve résumé façade.",
    # A longer document (> 160 tokens) to exercise sliding-window (local_attention=128, half_win=64) attention!
    " ".join([f"token_{i} function_{i % 17} variable_{i % 23} compute_hash_{i % 11}" for i in range(120)]),
    "Empty-ish: !@#$%^&*()   ",
]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def maxsim(q: np.ndarray, d: np.ndarray) -> float:
    if len(q) == 0 or len(d) == 0:
        return 0.0
    return float((q @ d.T).max(axis=1).sum())


def run_rust_dump(bin_path: Path, exported_dir: Path, weight_mode: str, max_length: int = 512) -> dict:
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.json"
        out = Path(td) / "out.json"
        inp.write_text(json.dumps({"queries": QUERIES, "documents": DOCUMENTS, "max_length": max_length}))
        env = os.environ.copy()
        env["RACINE_WEIGHTS"] = weight_mode
        subprocess.run(
            [str(bin_path), "dump-parity", str(exported_dir), str(inp), str(out)],
            check=True,
            env=env,
        )
        return json.loads(out.read_text())


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    workspace_root = root.parent.parent
    bin_path = workspace_root / "target/release/racine_cli"
    exported_dir = root / "exported"

    print("1. Loading PyTorch reference models (FP32)...")
    os.environ["HF_HUB_OFFLINE"] = "1"
    tok = AutoTokenizer.from_pretrained(str(MODELS["sparse"]), trust_remote_code=True, local_files_only=True)
    m_sparse = SparseEncoder(
        str(MODELS["sparse"]),
        trust_remote_code=True,
        local_files_only=True,
        model_kwargs={"dtype": torch.float32},
    )
    m_dense = SentenceTransformer(
        str(MODELS["dense"]),
        trust_remote_code=True,
        local_files_only=True,
        model_kwargs={"dtype": torch.float32},
    )
    m_late = MultiVectorEncoder(
        str(MODELS["late"]),
        trust_remote_code=True,
        local_files_only=True,
        model_kwargs={"dtype": torch.float32},
    )

    # Reference token IDs
    ref_q_ids = [tok("[Q] " + q, truncation=True, max_length=8192)["input_ids"] for q in QUERIES]
    ref_d_ids = [tok("[D] " + d, truncation=True, max_length=8192)["input_ids"] for d in DOCUMENTS]

    # Reference PyTorch outputs
    with torch.inference_mode():
        pt_sq = m_sparse.encode_query(QUERIES, convert_to_tensor=True).to_dense().float().cpu().numpy()
        pt_sd = m_sparse.encode_document(DOCUMENTS, convert_to_tensor=True).to_dense().float().cpu().numpy()
        pt_dq = m_dense.encode_query(QUERIES, convert_to_numpy=True)
        pt_dd = m_dense.encode_document(DOCUMENTS, convert_to_numpy=True)
        pt_lq = [t.float().cpu().numpy() for t in m_late.encode_query(QUERIES)]
        pt_ld = [t.float().cpu().numpy() for t in m_late.encode_document(DOCUMENTS)]

    for mode in ("f32", "int8"):
        print(f"\n================ PARITY CHECK: RACINE_WEIGHTS={mode} ================")
        rs = run_rust_dump(bin_path, exported_dir, mode, max_length=8192)

        # --- Tokenizer parity ---
        tok_ok = 0
        tok_tot = len(QUERIES) + len(DOCUMENTS)
        for i, (r_ids, p_ids) in enumerate(zip([x["ids"] for x in rs["sparse_queries"]], ref_q_ids)):
            if r_ids == p_ids:
                tok_ok += 1
            else:
                print(f"  [TOK MISMATCH Q{i}]")
                print(f"    rust: {r_ids}")
                print(f"    py  : {p_ids}")
        for i, (r_ids, p_ids) in enumerate(zip([x["ids"] for x in rs["sparse_docs"]], ref_d_ids)):
            if r_ids == p_ids:
                tok_ok += 1
            else:
                print(f"  [TOK MISMATCH D{i}]")
                print(f"    rust: {r_ids[:25]} (len={len(r_ids)})")
                print(f"    py  : {p_ids[:25]} (len={len(p_ids)})")
        print(f"  Tokenizer exact ID parity: {tok_ok}/{tok_tot}")

        # --- Dense-XS parity ---
        rs_dq = np.array([x["vec"] for x in rs["dense_queries"]], dtype=np.float32)
        rs_dd = np.array([x["vec"] for x in rs["dense_docs"]], dtype=np.float32)
        d_cos = [cosine(rs_dq[i], pt_dq[i]) for i in range(len(QUERIES))] + [
            cosine(rs_dd[i], pt_dd[i]) for i in range(len(DOCUMENTS))
        ]
        d_max_err = max(
            float(np.max(np.abs(rs_dq - pt_dq))),
            float(np.max(np.abs(rs_dd - pt_dd))),
        )
        print(
            f"  Dense-XS : min_cos={min(d_cos):.6f} mean_cos={np.mean(d_cos):.6f} max_abs_err={d_max_err:.6f}"
        )

        # --- Sparse-XS parity ---
        V = pt_sq.shape[1]
        rs_sq = np.zeros_like(pt_sq)
        for i, row in enumerate(rs["sparse_queries"]):
            for idx, w in zip(row["indices"], row["weights"]):
                rs_sq[i, idx] = w
        rs_sd = np.zeros_like(pt_sd)
        for i, row in enumerate(rs["sparse_docs"]):
            for idx, w in zip(row["indices"], row["weights"]):
                rs_sd[i, idx] = w
        s_cos = [cosine(rs_sq[i], pt_sq[i]) for i in range(len(QUERIES))] + [
            cosine(rs_sd[i], pt_sd[i]) for i in range(len(DOCUMENTS))
        ]
        pt_scores = pt_sq @ pt_sd.T
        rs_scores = rs_sq @ rs_sd.T
        s_score_corr = float(np.corrcoef(pt_scores.ravel(), rs_scores.ravel())[0, 1])
        s_max_err = max(
            float(np.max(np.abs(rs_sq - pt_sq))),
            float(np.max(np.abs(rs_sd - pt_sd))),
        )
        print(
            f"  Sparse-XS: min_cos={min(s_cos):.6f} mean_cos={np.mean(s_cos):.6f} score_r={s_score_corr:.6f} max_abs_err={s_max_err:.6f}"
        )

        # --- Late-XS parity ---
        l_cos = []
        len_mismatches = 0
        rs_lq = []
        for i, row in enumerate(rs["late_queries"]):
            arr = np.array(row["data"], dtype=np.float32).reshape(row["n_tokens"], row["dim"])
            rs_lq.append(arr)
            if arr.shape != pt_lq[i].shape:
                len_mismatches += 1
                print(f"  [LATE Q{i} shape mismatch] rust={arr.shape} py={pt_lq[i].shape}")
            else:
                for t in range(arr.shape[0]):
                    l_cos.append(cosine(arr[t], pt_lq[i][t]))
        rs_ld = []
        for i, row in enumerate(rs["late_docs"]):
            arr = np.array(row["data"], dtype=np.float32).reshape(row["n_tokens"], row["dim"])
            rs_ld.append(arr)
            if arr.shape != pt_ld[i].shape:
                len_mismatches += 1
                print(f"  [LATE D{i} shape mismatch] rust={arr.shape} py={pt_ld[i].shape}")
            else:
                for t in range(arr.shape[0]):
                    l_cos.append(cosine(arr[t], pt_ld[i][t]))
        pt_ms = np.array([[maxsim(q, d) for d in pt_ld] for q in pt_lq])
        rs_ms = np.array([[maxsim(q, d) for d in rs_ld] for q in rs_lq])
        l_score_corr = float(np.corrcoef(pt_ms.ravel(), rs_ms.ravel())[0, 1])
        print(
            f"  Late-XS  : len_mismatches={len_mismatches} min_tok_cos={min(l_cos):.6f} mean_tok_cos={np.mean(l_cos):.6f} maxsim_r={l_score_corr:.6f}"
        )


if __name__ == "__main__":
    main()
