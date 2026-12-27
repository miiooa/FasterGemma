#!/usr/bin/env python3
"""Inspect GGUF v3 files: metadata KV keys, tensor shapes/types/roles, and RMSNorm stats."""

from __future__ import annotations

import argparse
import json
import mmap
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FMT = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML tensor types: id -> (name, block_size, type_size_bytes)
# From ggml.h / ggml.c
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}


class GGUFReader:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        self.version = 0
        self.tensor_count = 0
        self.kv_count = 0
        self.metadata: dict[str, Any] = {}
        self.metadata_types: dict[str, str] = {}
        self.tensors: list[dict[str, Any]] = []
        self.data_offset = 0
        self._parse()

    def close(self) -> None:
        self.mm.close()
        self.f.close()

    def _read_fmt(self, fmt: str, size: int) -> Any:
        val = struct.unpack_from(fmt, self.mm, self.pos)[0]
        self.pos += size
        return val

    def _read_str(self) -> str:
        n = self._read_fmt("<Q", 8)
        s = self.mm[self.pos : self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def _read_value(self, vtype: int, key: str = "") -> tuple[Any, str]:
        if vtype in SCALAR_FMT:
            fmt, sz = SCALAR_FMT[vtype]
            return self._read_fmt(fmt, sz), f"scalar({vtype})"
        if vtype == GGUF_TYPE_STRING:
            return self._read_str(), "string"
        if vtype == GGUF_TYPE_ARRAY:
            elem_type = self._read_fmt("<I", 4)
            n = self._read_fmt("<Q", 8)
            if elem_type in SCALAR_FMT:
                fmt, sz = SCALAR_FMT[elem_type]
                if n > 32:
                    raw = self.mm[self.pos : self.pos + n * sz]
                    self.pos += n * sz
                    first_k = [struct.unpack_from(fmt, raw, i * sz)[0] for i in range(min(8, n))]
                    last_k = [struct.unpack_from(fmt, raw, (n - 4 + i) * sz)[0] for i in range(min(4, n))]
                    return {
                        "_array_summary": True,
                        "elem_type": elem_type,
                        "length": n,
                        "first": first_k,
                        "last": last_k,
                    }, f"array[{n}] of scalar({elem_type})"
                vals = [self._read_fmt(fmt, sz) for _ in range(n)]
                return vals, f"array[{n}] of scalar({elem_type})"
            elif elem_type == GGUF_TYPE_STRING:
                if n > 32:
                    first_k = []
                    last_k = []
                    # Need to walk all strings to advance pos accurately
                    for i in range(n):
                        slen = struct.unpack_from("<Q", self.mm, self.pos)[0]
                        self.pos += 8
                        if i < 10 or i >= n - 5:
                            s = self.mm[self.pos : self.pos + slen].decode("utf-8", errors="replace")
                            if i < 10:
                                first_k.append((i, s))
                            else:
                                last_k.append((i, s))
                        self.pos += slen
                    return {
                        "_array_summary": True,
                        "elem_type": "string",
                        "length": n,
                        "first": first_k,
                        "last": last_k,
                    }, f"array[{n}] of string"
                vals = [self._read_str() for _ in range(n)]
                return vals, f"array[{n}] of string"
            else:
                vals = [self._read_value(elem_type, key)[0] for _ in range(n)]
                return vals, f"array[{n}] of type({elem_type})"
        raise ValueError(f"Unsupported GGUF value type {vtype} for key {key}")

    def _parse(self) -> None:
        magic = self.mm[0:4]
        if magic != GGUF_MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        self.pos = 4
        self.version = self._read_fmt("<I", 4)
        self.tensor_count = self._read_fmt("<Q", 8)
        self.kv_count = self._read_fmt("<Q", 8)

        for _ in range(self.kv_count):
            key = self._read_str()
            vtype = self._read_fmt("<I", 4)
            val, tdesc = self._read_value(vtype, key)
            self.metadata[key] = val
            self.metadata_types[key] = tdesc

        for _ in range(self.tensor_count):
            name = self._read_str()
            n_dims = self._read_fmt("<I", 4)
            dims = [self._read_fmt("<Q", 8) for _ in range(n_dims)]
            ttype = self._read_fmt("<I", 4)
            offset = self._read_fmt("<Q", 8)
            tname, block_size, type_size = GGML_TYPES.get(ttype, (f"UNKNOWN_{ttype}", 1, 0))
            n_elem = 1
            for d in dims:
                n_elem *= d
            if block_size > 0 and type_size > 0:
                if dims[0] % block_size != 0:
                    raise ValueError(f"Tensor {name}: ne0={dims[0]} not divisible by block_size={block_size}")
                n_bytes = (n_elem // block_size) * type_size
            else:
                n_bytes = 0
            self.tensors.append(
                {
                    "name": name,
                    "dims": dims,  # GGML order: [ne0, ne1, ...] (ne0 = contiguous/innermost)
                    "type_id": ttype,
                    "type_name": tname,
                    "block_size": block_size,
                    "type_size": type_size,
                    "n_elem": n_elem,
                    "n_bytes": n_bytes,
                    "offset": offset,
                }
            )

        alignment = int(self.metadata.get("general.alignment", 32))
        rem = self.pos % alignment
        self.data_offset = self.pos if rem == 0 else self.pos + (alignment - rem)

    def read_tensor_f32(self, tensor: dict[str, Any]) -> np.ndarray:
        start = self.data_offset + tensor["offset"]
        end = start + tensor["n_bytes"]
        raw = self.mm[start:end]
        tname = tensor["type_name"]
        if tname == "F32":
            return np.frombuffer(raw, dtype=np.float32).copy()
        elif tname == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif tname == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            return (u16 << 16).view(np.float32)
        else:
            raise ValueError(f"read_tensor_f32 does not support {tname}")


def classify_role(name: str) -> str:
    m = re.match(r"^blk\.\d+\.(.+)$", name)
    if m:
        return f"blk.*.{m.group(1)}"
    return name


def format_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.3f} GiB ({n:,} B)"
    if n >= 1024**2:
        return f"{n / 1024**2:.2f} MiB ({n:,} B)"
    if n >= 1024:
        return f"{n / 1024:.2f} KiB ({n:,} B)"
    return f"{n} B"


def inspect_file(path: Path, json_out: Path | None = None) -> dict[str, Any]:
    r = GGUFReader(path)
    try:
        file_size = path.stat().st_size
        print("=" * 80)
        print(f"GGUF FILE: {path}")
        print(f"Size: {format_bytes(file_size)}")
        print(
            f"Version: {r.version} | KV count: {r.kv_count} | Tensor count: {r.tensor_count} | "
            f"Data offset: {r.data_offset} (alignment={r.metadata.get('general.alignment', 32)})"
        )
        print("=" * 80)

        print("\n--- METADATA KV KEYS ---")
        for k, v in r.metadata.items():
            tdesc = r.metadata_types[k]
            if isinstance(v, dict) and v.get("_array_summary"):
                print(
                    f"  {k} [{tdesc}]: len={v['length']}, first={v['first'][:5]}, last={v['last'][-3:]}"
                )
            elif isinstance(v, str) and len(v) > 200:
                print(f"  {k} [{tdesc}] (len={len(v)}): {v!r}")
            else:
                print(f"  {k} [{tdesc}]: {v!r}")

        # Unique quant types summary
        type_counts = Counter()
        type_bytes = Counter()
        type_elems = Counter()
        for t in r.tensors:
            key = (t["type_id"], t["type_name"], t["block_size"], t["type_size"])
            type_counts[key] += 1
            type_bytes[key] += t["n_bytes"]
            type_elems[key] += t["n_elem"]

        print("\n--- UNIQUE GGML QUANT TYPES ---")
        total_tensor_bytes = sum(t["n_bytes"] for t in r.tensors)
        for (tid, tname, bs, ts), cnt in sorted(type_counts.items()):
            b = type_bytes[(tid, tname, bs, ts)]
            pct = 100.0 * b / total_tensor_bytes if total_tensor_bytes else 0.0
            print(
                f"  type_id={tid:2d} {tname:8s} (block={bs:3d}, bytes/block={ts:3d}): "
                f"tensors={cnt:3d}, elems={type_elems[(tid, tname, bs, ts)]:13,d}, "
                f"bytes={format_bytes(b)} ({pct:5.2f}%)"
            )
        print(f"  TOTAL tensor payload: {format_bytes(total_tensor_bytes)}")

        # Breakdown by tensor role
        role_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in r.tensors:
            role_map[classify_role(t["name"])].append(t)

        print("\n--- TENSORS BY ROLE (GGML dims [ne0, ne1, ...]) ---")
        role_summary = {}
        for role in sorted(role_map.keys()):
            ts = role_map[role]
            shapes = Counter(tuple(t["dims"]) for t in ts)
            types = Counter(t["type_name"] for t in ts)
            bytes_per_type = Counter()
            layers_per_type: dict[str, list[int]] = defaultdict(list)
            for t in ts:
                bytes_per_type[t["type_name"]] += t["n_bytes"]
                m = re.match(r"^blk\.(\d+)\.", t["name"])
                if m:
                    layers_per_type[t["type_name"]].append(int(m.group(1)))
            total_b = sum(t["n_bytes"] for t in ts)
            type_str = ", ".join(
                f"{tn}x{c} ({format_bytes(bytes_per_type[tn])}"
                + (
                    f", layers={sorted(layers_per_type[tn])}"
                    if len(types) > 1 and layers_per_type[tn]
                    else ""
                )
                + ")"
                for tn, c in sorted(types.items())
            )
            shape_str = ", ".join(f"{list(sh)}x{c}" for sh, c in shapes.items())
            print(f"  {role:34s} | count={len(ts):2d} | shapes={shape_str:22s} | types={type_str}")
            role_summary[role] = {
                "count": len(ts),
                "shapes": {str(list(k)): v for k, v in shapes.items()},
                "types": dict(types),
                "bytes": total_b,
                "layers_by_type": {k: sorted(v) for k, v in layers_per_type.items()}
                if len(types) > 1
                else {},
            }

        # Check specific tokenizer tokens if available (special tokens)
        print("\n--- RMSNORM WEIGHT STATISTICS (checking +1.0 folding) ---")
        norm_roles = [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
            "attn_q_norm",
            "attn_k_norm",
            "output_norm",
        ]
        norm_stats = {}
        for nr in norm_roles:
            matching = [
                t
                for t in r.tensors
                if t["name"] == f"{nr}.weight" or t["name"].endswith(f".{nr}.weight")
            ]
            if not matching:
                print(f"  {nr:22s}: NOT FOUND")
                continue
            all_vals = []
            sample_info = []
            for idx, t in enumerate(matching):
                arr = r.read_tensor_f32(t)
                all_vals.append(arr)
                if idx in (0, len(matching) // 2, len(matching) - 1):
                    sample_info.append(
                        f"{t['name']}: mean={arr.mean():.4f}, median={np.median(arr):.4f}, "
                        f"min={arr.min():.4f}, max={arr.max():.4f}"
                    )
            cat = np.concatenate(all_vals)
            mean_v = float(cat.mean())
            med_v = float(np.median(cat))
            std_v = float(cat.std())
            min_v = float(cat.min())
            max_v = float(cat.max())
            p5, p95 = [float(x) for x in np.percentile(cat, [5, 95])]
            frac_gt_05 = float((cat > 0.5).mean())
            norm_stats[nr] = {
                "count": len(matching),
                "type": matching[0]["type_name"],
                "shape": matching[0]["dims"],
                "mean": mean_v,
                "median": med_v,
                "std": std_v,
                "min": min_v,
                "max": max_v,
                "p5": p5,
                "p95": p95,
                "frac_gt_0.5": frac_gt_05,
            }
            print(
                f"  {nr:22s} (n={len(matching):2d}, {matching[0]['type_name']}, shape={matching[0]['dims']}): "
                f"mean={mean_v:+.4f}, median={med_v:+.4f}, std={std_v:.4f}, "
                f"range=[{min_v:+.4f}, {max_v:+.4f}], p5..p95=[{p5:+.4f}, {p95:+.4f}], frac>0.5={frac_gt_05:.3f}"
            )
            for si in sample_info:
                print(f"      sample -> {si}")

        # Verify whether any tensor overlaps or has unexpected alignment
        print("\n--- TENSOR LIST SAMPLE (layer 0, layer 5, and non-block tensors) ---")
        for t in r.tensors:
            if not t["name"].startswith("blk.") or t["name"].startswith("blk.0.") or t["name"].startswith("blk.5."):
                print(
                    f"  {t['name']:36s} dims={str(t['dims']):16s} type={t['type_name']:6s} "
                    f"bytes={t['n_bytes']:12,d} offset={t['offset']:12,d}"
                )

        summary = {
            "file": str(path),
            "size_bytes": file_size,
            "version": r.version,
            "kv_count": r.kv_count,
            "tensor_count": r.tensor_count,
            "data_offset": r.data_offset,
            "metadata": r.metadata,
            "unique_types": [
                {
                    "type_id": tid,
                    "type_name": tname,
                    "block_size": bs,
                    "type_size": ts,
                    "tensor_count": cnt,
                    "n_elem": type_elems[(tid, tname, bs, ts)],
                    "n_bytes": type_bytes[(tid, tname, bs, ts)],
                }
                for (tid, tname, bs, ts), cnt in sorted(type_counts.items())
            ],
            "roles": role_summary,
            "norm_stats": norm_stats,
        }
        if json_out is not None:
            json_out.write_text(json.dumps(summary, indent=2, default=str))
        return summary
    finally:
        r.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect GGUF files in detail.")
    parser.add_argument("files", nargs="+", type=Path, help="GGUF file path(s)")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON dump path")
    args = parser.parse_args()

    results = []
    for p in args.files:
        results.append(inspect_file(p))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, default=str))
        print(f"\nSaved JSON summary to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
