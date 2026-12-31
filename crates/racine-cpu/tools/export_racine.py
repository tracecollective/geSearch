#!/usr/bin/env python3
"""Export Linkup Racine-XS HuggingFace checkpoints (sparse-xs, dense-xs, late-xs)
into compact binary `.racine` weight files + `.ractok` mmap BPE tokenizer files.

Usage:
    python3 tools/export_racine.py --all --out-dir exported/
    python3 tools/export_racine.py --model-dir /path/to/hf/snapshot --out exported/sparse-xs.racine
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

RACINE_MAGIC = b"RACINE01"
RACTOK_MAGIC = b"RACTOK01"
ALIGN = 64

DEFAULT_HF_MODELS = {
    "sparse-xs": "models--Linkup-Platform--linkup-racine-sparse-xs",
    "dense-xs": "models--Linkup-Platform--linkup-racine-dense-xs",
    "late-xs": "models--Linkup-Platform--linkup-racine-late-xs",
}


def resolve_hf_snapshot(cache_dir: Path, model_folder: str) -> Path:
    snaps = sorted((cache_dir / model_folder / "snapshots").iterdir())
    if not snaps:
        raise FileNotFoundError(f"No snapshots found under {cache_dir / model_folder}")
    return snaps[-1]


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 bfloat16."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    return ((u + rounding_bias) >> 16).astype(np.uint16)


def detect_kind(model_dir: Path, config: dict[str, Any]) -> str:
    archs = config.get("architectures", [])
    if "SpladeModel" in archs:
        return "sparse"
    if (model_dir / "1_Dense" / "model.safetensors").exists():
        return "late"
    return "dense"


def export_model(model_dir: Path, out_path: Path, weight_dtype: str = "bf16") -> None:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    st_cfg_path = model_dir / "config_sentence_transformers.json"
    st_cfg = json.loads(st_cfg_path.read_text(encoding="utf-8")) if st_cfg_path.exists() else {}

    kind = detect_kind(model_dir, config)
    tensors_raw: dict[str, np.ndarray] = {}

    # Load main safetensors
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            # Strip optional leading "model." prefix so sparse/dense/late share canonical names
            canon = k[6:] if k.startswith("model.") else k
            if t.dtype == torch.int64:
                tensors_raw[canon] = t.numpy().astype(np.int32)
            else:
                tensors_raw[canon] = t.float().numpy()

    # Load 1_Dense projection for late-xs
    late_dim = 0
    if kind == "late":
        dense_sf = model_dir / "1_Dense" / "model.safetensors"
        with safe_open(dense_sf, framework="pt", device="cpu") as f:
            tensors_raw["late_proj.weight"] = f.get_tensor("linear.weight").float().numpy()
            if "linear.bias" in f.keys():
                tensors_raw["late_proj.bias"] = f.get_tensor("linear.bias").float().numpy()
        late_dim = int(tensors_raw["late_proj.weight"].shape[0])

    # Determine layer types & rope thetas
    layer_types = config["layer_types"]
    rope_params = config.get("rope_parameters", {})
    global_rope_theta = float(
        rope_params.get("full_attention", {}).get("rope_theta", config.get("global_rope_theta", 160000.0))
    )
    local_rope_theta = float(
        rope_params.get("sliding_attention", {}).get("rope_theta", config.get("local_rope_theta", 10000.0))
    )

    prompts = st_cfg.get("prompts", {})
    query_prefix = config.get("query_prefix", prompts.get("query", "[Q] "))
    document_prefix = config.get("document_prefix", prompts.get("document", "[D] "))

    # Build payload blobs with 64-byte alignment
    # Keep 1D norms/biases in F32 for precision; 2D matrices in bf16 (or f32)
    tensor_meta: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    offset = 0

    for name in sorted(tensors_raw.keys()):
        arr = tensors_raw[name]
        if arr.dtype == np.int32:
            dtype_str = "i32"
            raw_bytes = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        elif arr.ndim == 2 and weight_dtype == "bf16":
            dtype_str = "bf16"
            raw_bytes = np.ascontiguousarray(f32_to_bf16_u16(arr), dtype="<u2").tobytes()
        else:
            dtype_str = "f32"
            raw_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()

        pad = (ALIGN - (offset % ALIGN)) % ALIGN
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad

        tensor_meta.append(
            {
                "name": name,
                "dtype": dtype_str,
                "shape": list(arr.shape),
                "offset": offset,
                "nbytes": len(raw_bytes),
            }
        )
        blobs.append(raw_bytes)
        offset += len(raw_bytes)

    header = {
        "kind": kind,
        "vocab_size": int(config["vocab_size"]),
        "hidden_size": int(config["hidden_size"]),
        "intermediate_size": int(config["intermediate_size"]),
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "num_attention_heads": int(config["num_attention_heads"]),
        "local_attention": int(config.get("local_attention", 128)),
        "norm_eps": float(config.get("norm_eps", 1e-5)),
        "global_rope_theta": global_rope_theta,
        "local_rope_theta": local_rope_theta,
        "layer_types": layer_types,
        "hidden_activation": config.get("hidden_activation", "gelu"),
        "classifier_activation": config.get("classifier_activation", "silu"),
        "logit_shift": float(config.get("logit_shift", 6.0)),
        "logit_sigma": float(config.get("logit_sigma", 1.0)),
        "position_top_k": int(config["position_top_k"]) if config.get("position_top_k") is not None else 0,
        "has_vocab_fold": "vocab_fold_index" in tensors_raw,
        "late_dim": late_dim,
        "normalize_level": int(tok_cfg.get("normalize_level", 5)),
        "add_prefix_space": bool(config.get("add_prefix_space", tok_cfg.get("add_prefix_space", True))),
        "query_prefix": query_prefix,
        "document_prefix": document_prefix,
        "max_position_embeddings": int(config.get("max_position_embeddings", 8192)),
        "tensors": tensor_meta,
    }

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # File layout:
    #   [0..8]   RACINE01
    #   [8..12]  header_len (u32 LE)
    #   [12..12+header_len] JSON header
    #   [pad to 64-byte boundary]
    #   [data_start..] tensor payloads
    preamble_len = 12 + len(header_bytes)
    header_pad = (ALIGN - (preamble_len % ALIGN)) % ALIGN

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(RACINE_MAGIC)
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        if header_pad:
            f.write(b"\x00" * header_pad)
        for b in blobs:
            f.write(b)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {kind:6s} -> {out_path} ({size_mb:.2f} MiB, {len(tensor_meta)} tensors)")


def hash_u64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return x


def bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 / HuggingFace ByteLevel byte->char mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def export_tokenizer(tokenizer_json: Path, out_path: Path) -> None:
    doc = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = doc["model"]
    assert model["type"] == "BPE", f"Expected BPE tokenizer, got {model['type']}"

    vocab: dict[str, int] = {k: int(v) for k, v in model["vocab"].items()}
    added_tokens: list[dict[str, Any]] = doc.get("added_tokens", [])
    for tok in added_tokens:
        vocab[tok["content"]] = int(tok["id"])

    b2u = bytes_to_unicode()
    byte_tok_ids = [vocab[b2u[b]] for b in range(256)]

    merges = model["merges"]
    # Choose power-of-2 capacity >= 2 * len(merges) for <50% load factor
    merge_cap = 1
    while merge_cap < len(merges) * 2:
        merge_cap <<= 1
    mask = merge_cap - 1

    # Table entries: (key: u64, rank: u32, merged_id: u32) -> 16 bytes each
    EMPTY_U64 = 0xFFFFFFFFFFFFFFFF
    keys = [EMPTY_U64] * merge_cap
    ranks = [0] * merge_cap
    merged_ids = [0] * merge_cap

    for rank, entry in enumerate(merges):
        if isinstance(entry, list):
            a_s, b_s = entry[0], entry[1]
        else:
            a_s, b_s = entry.split(" ", 1)
        a_id = vocab[a_s]
        b_id = vocab[b_s]
        m_id = vocab[a_s + b_s]
        key = (a_id << 32) | b_id
        slot = hash_u64(key) & mask
        while keys[slot] != EMPTY_U64 and keys[slot] != key:
            slot = (slot + 1) & mask
        if keys[slot] == EMPTY_U64:
            keys[slot] = key
            ranks[slot] = rank
            merged_ids[slot] = m_id

    specials = []
    for tok in added_tokens:
        specials.append((tok["content"], int(tok["id"])))
    specials.sort(key=lambda x: (-len(x[0]), x[0]))

    cls_id = vocab["[CLS]"]
    sep_id = vocab["[SEP]"]
    pad_id = vocab["[PAD]"]
    unk_id = vocab["[UNK]"]
    q_id = vocab["[Q]"]
    d_id = vocab["[D]"]
    underscore_space_id = vocab["\u0120_"]  # "Ġ_" for late-xs document skiplist

    # Pack binary .ractok
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(RACTOK_MAGIC)
        f.write(
            struct.pack(
                "<IIIIIIII",
                cls_id,
                sep_id,
                pad_id,
                unk_id,
                q_id,
                d_id,
                underscore_space_id,
                merge_cap,
            )
        )
        # 256 byte token IDs
        f.write(struct.pack("<256I", *byte_tok_ids))
        # Special tokens table: count (u32), then [len: u16, id: u32, utf8 bytes]
        f.write(struct.pack("<I", len(specials)))
        for s, tid in specials:
            sb = s.encode("utf-8")
            f.write(struct.pack("<HI", len(sb), tid))
            f.write(sb)
        # Pad to 8-byte alignment before merge table
        pos = f.tell()
        pad = (8 - (pos % 8)) % 8
        if pad:
            f.write(b"\x00" * pad)
        # Write merge table as interleaved (u64 key, u32 rank, u32 merged_id)
        buf = bytearray(merge_cap * 16)
        for i in range(merge_cap):
            struct.pack_into("<QII", buf, i * 16, keys[i], ranks[i], merged_ids[i])
        f.write(buf)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported tokenizer -> {out_path} ({size_mb:.2f} MiB, {len(merges)} merges, cap={merge_cap})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true", help="Export all 3 cached Racine-XS models")
    p.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("exported"))
    p.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    args = p.parse_args()

    if args.all:
        tok_exported = False
        for name, folder in DEFAULT_HF_MODELS.items():
            snap = resolve_hf_snapshot(args.hf_cache, folder)
            export_model(snap, args.out_dir / f"{name}.racine", weight_dtype=args.dtype)
            if not tok_exported:
                export_tokenizer(snap / "tokenizer.json", args.out_dir / "tokenizer.ractok")
                tok_exported = True
    else:
        if not args.model_dir or not args.out:
            p.error("Provide --all or both --model-dir and --out")
        export_model(args.model_dir, args.out, weight_dtype=args.dtype)
        export_tokenizer(args.model_dir / "tokenizer.json", args.out.with_suffix(".ractok"))


if __name__ == "__main__":
    main()
