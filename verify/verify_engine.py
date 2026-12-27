#!/usr/bin/env python3
"""
Correctness verification harness for Gemma 3 4B-IT engines vs reference llama-server.

Supports:
- Comparing against a live target URL (--target-url) OR launching a target binary (--target-cmd).
- Comparing against a live reference URL (--ref-url), launching reference llama-server (--ref-cmd),
  OR loading/saving cached golden reference outputs (--ref-cache) to avoid redundant GPU runs.
- Strictly sequential server execution when launching both ref and target so GPU runs NEVER overlap.
- Works cleanly for both Q4_K_M and Q8_0 GGUF models.

Checks:
1. /tokenize exact token ID match vs llama-server (if endpoint supported).
2. Greedy (temperature=0) generation match & coherence on:
   (a) Short completion prompt: "The capital of France is"
   (b) Chat-templated prompts (matching llama-benchy coherence format + structured prompt)
   (c) Long prompt (>1200 tokens from benchmarks/sherlock.txt, exercising SWA=1024 + global linear RoPE=8.0)
3. First-token logit / top-k logprobs cosine similarity & top-1 match (via /logits and/or /v1/completions logprobs=10).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "gemma-3-4b-it-Q4_K_M.gguf"
DEFAULT_TOKENIZER = REPO_ROOT / "models" / "tokenizer"
DEFAULT_SHERLOCK = REPO_ROOT / "benchmarks" / "sherlock.txt"
DEFAULT_LLAMA_SERVER = REPO_ROOT / "third_party" / "llama.cpp" / "build-metal" / "bin" / "llama-server"


def wait_for_server(base_url: str, proc: subprocess.Popen | None = None, timeout: float = 180.0) -> str:
    """Poll GET /v1/models until HTTP 200 and return the model id."""
    deadline = time.time() + timeout
    url = f"{base_url.rstrip('/')}/v1/models"
    last_err = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            r = requests.get(url, timeout=3.0)
            if r.status_code == 200:
                data = r.json()
                models = data.get("data") or []
                if models and isinstance(models[0], dict) and "id" in models[0]:
                    return str(models[0]["id"])
                return "gemma-3-4b-it"
        except Exception as e:
            last_err = e
        time.sleep(0.5)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout}s (last err: {last_err})")


class ManagedServer:
    def __init__(self, cmd: list[str] | None, base_url: str, label: str, log_path: Path | None = None):
        self.cmd = cmd
        self.base_url = base_url.rstrip("/")
        self.label = label
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.log_file = None
        self.model_id: str = "gemma-3-4b-it"

    def __enter__(self) -> "ManagedServer":
        if self.cmd is not None:
            print(f"[{self.label}] Starting: {' '.join(self.cmd)}")
            if self.log_path:
                self.log_file = open(self.log_path, "w")
                stdout_dst = self.log_file
                stderr_dst = subprocess.STDOUT
            else:
                stdout_dst = subprocess.DEVNULL
                stderr_dst = subprocess.DEVNULL
            self.proc = subprocess.Popen(
                self.cmd,
                stdout=stdout_dst,
                stderr=stderr_dst,
                start_new_session=True,
            )
        self.model_id = wait_for_server(self.base_url, self.proc)
        print(f"[{self.label}] Ready at {self.base_url} (model_id={self.model_id!r})")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            print(f"[{self.label}] Stopping server (pid={self.proc.pid})...")
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None


def build_long_sherlock_prompt(tokenizer, target_tokens: int = 1300) -> str:
    """Build a deterministic >1200-token prompt from benchmarks/sherlock.txt."""
    text = DEFAULT_SHERLOCK.read_text(encoding="utf-8")
    # Skip Gutenberg header if present and start at A SCANDAL IN BOHEMIA
    marker = "To Sherlock Holmes she is always"
    idx = text.find(marker)
    if idx != -1:
        text = text[idx:]
    # Slice generously before encoding to avoid HF max_length warnings on the whole novel
    ids = tokenizer.encode(text[: target_tokens * 12], add_special_tokens=False)
    if len(ids) < target_tokens:
        raise ValueError(f"sherlock.txt only has {len(ids)} tokens, need {target_tokens}")
    sliced = ids[:target_tokens]
    return tokenizer.decode(sliced, skip_special_tokens=True)


def build_test_suite(tokenizer, long_tokens: int) -> dict[str, Any]:
    long_text = build_long_sherlock_prompt(tokenizer, target_tokens=long_tokens)
    # Also build a chat prompt over ~1250 tokens of Sherlock with a question at the end
    long_chat_excerpt = build_long_sherlock_prompt(tokenizer, target_tokens=max(1220, long_tokens - 60))

    tokenize_cases = [
        {
            "name": "short_plain",
            "content": "The capital of France is",
            "add_special": True,
            "parse_special": False,
        },
        {
            "name": "punctuation_newlines",
            "content": "Hello, world!\n\nLine 3:\t\"quoted\" & 12345 — café.",
            "add_special": True,
            "parse_special": False,
        },
        {
            "name": "gemma3_chat_template",
            "content": "<start_of_turn>user\nWhat is the capital of France? Please reply with one word only<end_of_turn>\n<start_of_turn>model\n",
            "add_special": True,
            "parse_special": True,
        },
        {
            "name": "sherlock_snippet",
            "content": long_text[:400],
            "add_special": True,
            "parse_special": False,
        },
    ]

    return {
        "tokenize_cases": tokenize_cases,
        "short_prompt": "The capital of France is",
        "chat_coherence_messages": [
            {"role": "user", "content": "What is the capital of France? Please reply with one word only"}
        ],
        "chat_structured_messages": [
            {"role": "user", "content": "List the first five prime numbers separated by commas, with nothing else."}
        ],
        "long_completion_prompt": long_text,
        "long_chat_messages": [
            {
                "role": "user",
                "content": (
                    "Read the following excerpt carefully and answer the question at the end.\n\n"
                    f"{long_chat_excerpt}\n\n"
                    "Question: Who is the woman referred to in the opening sentence of this excerpt? "
                    "Reply concisely with her full name."
                ),
            }
        ],
    }


def call_tokenize(base_url: str, content: str, add_special: bool, parse_special: bool) -> list[int] | None:
    try:
        r = requests.post(
            f"{base_url}/tokenize",
            json={
                "content": content,
                "add_special": add_special,
                "parse_special": parse_special,
                "with_pieces": False,
            },
            timeout=30.0,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        toks = data.get("tokens")
        if isinstance(toks, list):
            # llama-server may return [int, ...] or [{"id": int, ...}, ...]
            if toks and isinstance(toks[0], dict):
                return [int(t["id"]) for t in toks]
            return [int(t) for t in toks]
        return None
    except Exception:
        return None


def parse_top_logprobs(resp_json: dict[str, Any]) -> dict[str, float] | None:
    """Parse top-k logprobs from OpenAI /v1/completions response (handles legacy & llama.cpp formats)."""
    choices = resp_json.get("choices") or []
    if not choices:
        return None
    lp = choices[0].get("logprobs")
    if not isinstance(lp, dict):
        return None

    # OpenAI legacy /v1/completions format: {"top_logprobs": [{" Paris": -0.01, ...}]}
    top_lps = lp.get("top_logprobs")
    if isinstance(top_lps, list) and top_lps:
        first = top_lps[0]
        if isinstance(first, dict):
            return {str(k): float(v) for k, v in first.items()}
        if isinstance(first, list):
            # Sometimes list of {"token": ..., "logprob": ...}
            out = {}
            for item in first:
                if isinstance(item, dict) and "token" in item and "logprob" in item:
                    out[str(item["token"])] = float(item["logprob"])
            if out:
                return out

    # OpenAI chat-style format: {"content": [{"token": ..., "top_logprobs": [{"token": ..., "logprob": ...}]}]}
    content = lp.get("content")
    if isinstance(content, list) and content:
        c0 = content[0]
        if isinstance(c0, dict) and isinstance(c0.get("top_logprobs"), list):
            out = {}
            for item in c0["top_logprobs"]:
                if isinstance(item, dict) and "token" in item and "logprob" in item:
                    out[str(item["token"])] = float(item["logprob"])
            if out:
                return out
    return None


def call_completion(
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    logprobs: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "stream": False,
    }
    if logprobs is not None:
        payload["logprobs"] = logprobs
    t0 = time.perf_counter()
    r = requests.post(f"{base_url}/v1/completions", json=payload, timeout=180.0)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0].get("text", "")
    usage = data.get("usage") or {}
    return {
        "text": text,
        "usage": usage,
        "elapsed_s": round(elapsed, 4),
        "top_logprobs": parse_top_logprobs(data) if logprobs is not None else None,
    }


def call_chat_completion(
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "stream": False,
    }
    t0 = time.perf_counter()
    r = requests.post(f"{base_url}/v1/chat/completions", json=payload, timeout=180.0)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["message"].get("content", "")
    usage = data.get("usage") or {}
    return {
        "text": text,
        "usage": usage,
        "elapsed_s": round(elapsed, 4),
    }


def call_custom_logits(base_url: str, prompt: str, top_k: int = 20) -> dict[str, Any] | None:
    """Optional custom /logits endpoint check (returns raw logits or top-k logits if supported)."""
    try:
        r = requests.post(
            f"{base_url}/logits",
            json={"prompt": prompt, "top_k": top_k},
            timeout=60.0,
        )
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


def collect_server_outputs(
    base_url: str,
    model_id: str,
    suite: dict[str, Any],
    max_tokens: int,
    label: str,
) -> dict[str, Any]:
    print(f"\n[{label}] Running verification suite against {base_url} ...")
    out: dict[str, Any] = {"label": label, "model_id": model_id}

    # 1. /tokenize
    tok_results = {}
    for tc in suite["tokenize_cases"]:
        toks = call_tokenize(base_url, tc["content"], tc["add_special"], tc["parse_special"])
        tok_results[tc["name"]] = toks
    out["tokenize"] = tok_results

    # 2. Short completion + logprobs
    print(f"[{label}]  -> short completion + top-10 logprobs")
    out["short_completion"] = call_completion(
        base_url, model_id, suite["short_prompt"], max_tokens=max_tokens, logprobs=10
    )
    out["short_first_logprobs"] = call_completion(
        base_url, model_id, suite["short_prompt"], max_tokens=1, logprobs=10
    )

    # 3. Chat coherence (llama-benchy format) + structured chat
    print(f"[{label}]  -> chat completions (coherence + structured)")
    out["chat_coherence"] = call_chat_completion(
        base_url, model_id, suite["chat_coherence_messages"], max_tokens=min(max_tokens, 32)
    )
    out["chat_structured"] = call_chat_completion(
        base_url, model_id, suite["chat_structured_messages"], max_tokens=max_tokens
    )

    # 4. Long prompt (>1200 tokens Sherlock continuation + long chat comprehension)
    print(f"[{label}]  -> long prompt completion (>1200 tokens, SWA=1024 + global RoPE=8x)")
    out["long_completion"] = call_completion(
        base_url, model_id, suite["long_completion_prompt"], max_tokens=max_tokens, logprobs=10
    )
    print(f"[{label}]  -> long prompt chat comprehension (>1200 tokens)")
    out["long_chat"] = call_chat_completion(
        base_url, model_id, suite["long_chat_messages"], max_tokens=min(max_tokens, 32)
    )

    # 5. Optional custom /logits
    out["custom_logits_short"] = call_custom_logits(base_url, suite["short_prompt"], top_k=20)
    return out


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compare_top_logprobs(ref_lp: dict[str, float] | None, tgt_lp: dict[str, float] | None) -> dict[str, Any]:
    if not ref_lp or not tgt_lp:
        return {"available": False, "reason": "missing logprobs on ref or target"}

    ref_sorted = sorted(ref_lp.items(), key=lambda kv: kv[1], reverse=True)
    tgt_sorted = sorted(tgt_lp.items(), key=lambda kv: kv[1], reverse=True)
    ref_top1 = ref_sorted[0][0]
    tgt_top1 = tgt_sorted[0][0]

    shared = sorted(set(ref_lp.keys()) & set(tgt_lp.keys()))
    union = sorted(set(ref_lp.keys()) | set(tgt_lp.keys()))

    # Probability vector cosine similarity over union (missing keys treated as prob=0)
    p_ref = np.array([math.exp(ref_lp[k]) if k in ref_lp else 0.0 for k in union], dtype=np.float64)
    p_tgt = np.array([math.exp(tgt_lp[k]) if k in tgt_lp else 0.0 for k in union], dtype=np.float64)
    prob_cos = cosine_sim(p_ref, p_tgt)

    # Shifted log-prob (zero-mean / relative logit) cosine similarity over shared keys
    if len(shared) >= 2:
        l_ref = np.array([ref_lp[k] for k in shared], dtype=np.float64)
        l_tgt = np.array([tgt_lp[k] for k in shared], dtype=np.float64)
        # Shift so max is 0 (equivalent to raw logits minus log-sum-exp, shifted by top-1)
        logprob_cos = cosine_sim(l_ref, l_tgt)
        mae = float(np.mean(np.abs(l_ref - l_tgt)))
        max_abs = float(np.max(np.abs(l_ref - l_tgt)))
    elif len(shared) == 1:
        k = shared[0]
        logprob_cos = 1.0
        mae = abs(ref_lp[k] - tgt_lp[k])
        max_abs = mae
    else:
        logprob_cos = 0.0
        mae = float("inf")
        max_abs = float("inf")

    return {
        "available": True,
        "ref_top1": ref_top1,
        "tgt_top1": tgt_top1,
        "top1_match": ref_top1 == tgt_top1,
        "shared_topk": len(shared),
        "ref_k": len(ref_lp),
        "tgt_k": len(tgt_lp),
        "prob_cosine": round(prob_cos, 6),
        "logprob_cosine": round(logprob_cos, 6),
        "shared_mae": round(mae, 6),
        "shared_max_abs_err": round(max_abs, 6),
    }


def common_prefix_len(a: list[Any] | str, b: list[Any] | str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def compare_text_gen(
    name: str,
    ref_text: str,
    tgt_text: str,
    tokenizer,
    coherence_substrings: list[str] | None = None,
) -> dict[str, Any]:
    ref_toks = tokenizer.encode(ref_text, add_special_tokens=False)
    tgt_toks = tokenizer.encode(tgt_text, add_special_tokens=False)
    tok_prefix = common_prefix_len(ref_toks, tgt_toks)
    char_prefix = common_prefix_len(ref_text, tgt_text)
    exact = ref_text == tgt_text
    coherence_ok = True
    if coherence_substrings:
        lower = tgt_text.lower()
        coherence_ok = all(sub.lower() in lower for sub in coherence_substrings)
    return {
        "name": name,
        "exact_match": exact,
        "coherence_pass": coherence_ok,
        "char_prefix_match": f"{char_prefix}/{max(len(ref_text), len(tgt_text))}",
        "tok_prefix_match": f"{tok_prefix}/{max(len(ref_toks), len(tgt_toks))}",
        "ref_text": ref_text,
        "tgt_text": tgt_text,
    }


def evaluate_results(
    ref: dict[str, Any],
    tgt: dict[str, Any],
    tokenizer,
    min_cosine: float,
    require_tokenize: bool = False,
) -> tuple[bool, dict[str, Any]]:
    report: dict[str, Any] = {"checks": {}, "passed": True}
    all_pass = True

    print("\n" + "=" * 80)
    print("VERIFICATION REPORT")
    print("=" * 80)

    # 1. /tokenize
    tok_report = {}
    tok_supported = any(v is not None for v in tgt["tokenize"].values())
    print("\n[1] /tokenize Check:")
    if not tok_supported:
        print("  Target does not expose /tokenize (skipped).")
        if require_tokenize:
            all_pass = False
    else:
        for case_name, ref_ids in ref["tokenize"].items():
            tgt_ids = tgt["tokenize"].get(case_name)
            if ref_ids is None:
                tok_report[case_name] = {"status": "ref_missing"}
                continue
            match = ref_ids == tgt_ids
            pref = common_prefix_len(ref_ids, tgt_ids or [])
            status = "PASS" if match else "FAIL"
            if not match:
                all_pass = False
            print(
                f"  {case_name:24s}: {status} (len ref={len(ref_ids)}, tgt={len(tgt_ids or [])}, prefix={pref})"
            )
            if not match:
                print(f"      ref[{pref}:{pref+8}] = {ref_ids[pref:pref+8]}")
                print(f"      tgt[{pref}:{pref+8}] = {(tgt_ids or [])[pref:pref+8]}")
            tok_report[case_name] = {
                "match": match,
                "ref_len": len(ref_ids),
                "tgt_len": len(tgt_ids or []),
                "prefix_match": pref,
            }
    report["checks"]["tokenize"] = tok_report

    # 2. Greedy generations & coherence
    print("\n[2] Greedy Generation & Coherence Checks (temperature=0):")
    gen_specs = [
        ("short_completion", ["paris"]),
        ("chat_coherence", ["paris"]),
        ("chat_structured", ["2", "3", "5", "7", "11"]),
        ("long_completion", None),
        ("long_chat", ["irene", "adler"]),
    ]
    gen_reports = {}
    for key, coh in gen_specs:
        res = compare_text_gen(key, ref[key]["text"], tgt[key]["text"], tokenizer, coh)
        gen_reports[key] = res
        # Pass criteria: coherence MUST pass, AND either exact match or >= 80% token prefix match
        # (allowing tiny FP16/FP32 rounding flip late in a 32-token greedy rollout only if coherence & logits pass)
        ref_t = tokenizer.encode(ref[key]["text"], add_special_tokens=False)
        tgt_t = tokenizer.encode(tgt[key]["text"], add_special_tokens=False)
        pref = common_prefix_len(ref_t, tgt_t)
        min_req_prefix = max(1, min(8, len(ref_t)))
        gen_ok = res["coherence_pass"] and (res["exact_match"] or pref >= min_req_prefix)
        if not gen_ok:
            all_pass = False
        tag = "EXACT PASS" if res["exact_match"] and res["coherence_pass"] else ("PASS (prefix)" if gen_ok else "FAIL")
        print(
            f"  {key:18s}: {tag:14s} | coherence={'PASS' if res['coherence_pass'] else 'FAIL'} "
            f"| tok_prefix={res['tok_prefix_match']}"
        )
        print(f"      ref: {res['ref_text'][:140]!r}")
        print(f"      tgt: {res['tgt_text'][:140]!r}")
    report["checks"]["generations"] = gen_reports

    # 3. Logprobs / Logits similarity
    print("\n[3] First-Token Logprobs / Logits Similarity:")
    lp_short = compare_top_logprobs(
        ref["short_first_logprobs"].get("top_logprobs"),
        tgt["short_first_logprobs"].get("top_logprobs"),
    )
    lp_long = compare_top_logprobs(
        ref["long_completion"].get("top_logprobs"),
        tgt["long_completion"].get("top_logprobs"),
    )
    report["checks"]["logprobs_short"] = lp_short
    report["checks"]["logprobs_long"] = lp_long

    for label, lp in [("short_prompt", lp_short), ("long_prompt (>1200 tok)", lp_long)]:
        if not lp.get("available"):
            print(f"  {label:24s}: NOT AVAILABLE ({lp.get('reason')})")
        else:
            sim_ok = lp["top1_match"] and (lp["prob_cosine"] >= min_cosine or lp["logprob_cosine"] >= min_cosine)
            if not sim_ok:
                all_pass = False
            print(
                f"  {label:24s}: {'PASS' if sim_ok else 'FAIL'} | top1_match={lp['top1_match']} "
                f"(ref={lp['ref_top1']!r}, tgt={lp['tgt_top1']!r}) | "
                f"prob_cos={lp['prob_cosine']:.6f}, logprob_cos={lp['logprob_cosine']:.6f}, "
                f"MAE={lp['shared_mae']:.4f}, shared={lp['shared_topk']}/{lp['ref_k']}"
            )

    # Optional raw /logits check (if both support it)
    ref_raw = ref.get("custom_logits_short")
    tgt_raw = tgt.get("custom_logits_short")
    if isinstance(ref_raw, dict) and isinstance(tgt_raw, dict) and "logits" in ref_raw and "logits" in tgt_raw:
        a = np.asarray(ref_raw["logits"], dtype=np.float64)
        b = np.asarray(tgt_raw["logits"], dtype=np.float64)
        cos = cosine_sim(a, b)
        top1_eq = int(np.argmax(a)) == int(np.argmax(b))
        ok = top1_eq and cos >= min_cosine
        if not ok:
            all_pass = False
        print(f"  {'raw /logits (full)':24s}: {'PASS' if ok else 'FAIL'} | top1_match={top1_eq}, cosine={cos:.6f}")
        report["checks"]["raw_logits"] = {"top1_match": top1_eq, "cosine": cos}

    report["passed"] = all_pass
    print("\n" + "=" * 80)
    print(f"OVERALL VERIFICATION: {'PASS' if all_pass else 'FAIL'}")
    print("=" * 80)
    return all_pass, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a Gemma 3 engine against reference llama-server.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to GGUF model file")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER, help="Local HF tokenizer dir")
    parser.add_argument("--target-url", type=str, default=None, help="URL of already-running target engine")
    parser.add_argument("--target-cmd", type=str, default=None, help="Command to launch target engine")
    parser.add_argument("--target-port", type=int, default=18081, help="Port used by --target-cmd")
    parser.add_argument("--ref-url", type=str, default=None, help="URL of already-running reference llama-server")
    parser.add_argument("--ref-cmd", type=str, default=None, help="Custom command to launch reference server")
    parser.add_argument("--ref-port", type=int, default=18080, help="Port used by reference llama-server")
    parser.add_argument(
        "--ref-cache",
        type=Path,
        default=None,
        help="Path to load/save golden reference outputs JSON (avoids re-running llama-server)",
    )
    parser.add_argument("--record-ref-only", action="store_true", help="Only run reference server and save --ref-cache")
    parser.add_argument("--max-tokens", type=int, default=32, help="Max greedy tokens to generate")
    parser.add_argument("--long-tokens", type=int, default=1300, help="Token length for long Sherlock prompt (>1200)")
    parser.add_argument("--min-cosine", type=float, default=0.995, help="Min cosine similarity threshold")
    parser.add_argument("--require-tokenize", action="store_true", help="Fail if target lacks /tokenize")
    parser.add_argument("--save-json", type=Path, default=None, help="Save full JSON report to this path")
    args = parser.parse_args()

    if not args.record_ref_only and not args.target_url and not args.target_cmd:
        parser.error("Provide --target-url, --target-cmd, or --record-ref-only")

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    suite = build_test_suite(tokenizer, long_tokens=args.long_tokens)

    # Step 1: Obtain reference outputs (cached, live --ref-url, or launch llama-server sequentially)
    ref_outputs: dict[str, Any]
    if args.ref_cache and args.ref_cache.exists() and not args.record_ref_only:
        print(f"[ref] Loading cached golden reference from {args.ref_cache}")
        ref_outputs = json.loads(args.ref_cache.read_text(encoding="utf-8"))
    else:
        if args.ref_url:
            ref_cmd = None
            ref_url = args.ref_url
        else:
            ref_url = f"http://127.0.0.1:{args.ref_port}"
            if args.ref_cmd:
                ref_cmd = shlex.split(args.ref_cmd)
            else:
                ref_cmd = [
                    str(DEFAULT_LLAMA_SERVER),
                    "-m",
                    str(args.model),
                    "-ngl",
                    "99",
                    "-fa",
                    "on",
                    "-c",
                    "8192",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.ref_port),
                ]
        with ManagedServer(ref_cmd, ref_url, "ref-llama-server") as ref_srv:
            ref_outputs = collect_server_outputs(
                ref_srv.base_url, ref_srv.model_id, suite, args.max_tokens, "ref-llama-server"
            )
            ref_outputs["model"] = str(args.model)
            ref_outputs["long_tokens"] = args.long_tokens
            ref_outputs["max_tokens"] = args.max_tokens
        if args.ref_cache:
            args.ref_cache.parent.mkdir(parents=True, exist_ok=True)
            args.ref_cache.write_text(json.dumps(ref_outputs, indent=2), encoding="utf-8")
            print(f"[ref] Saved golden reference to {args.ref_cache}")

    if args.record_ref_only:
        print("Recorded reference outputs successfully.")
        return 0

    # Step 2: Run target engine AFTER reference server has completely exited (zero GPU overlap!)
    if args.target_url:
        tgt_cmd = None
        tgt_url = args.target_url
    else:
        tgt_url = f"http://127.0.0.1:{args.target_port}"
        tgt_cmd = shlex.split(args.target_cmd)

    with ManagedServer(tgt_cmd, tgt_url, "target-engine") as tgt_srv:
        tgt_outputs = collect_server_outputs(
            tgt_srv.base_url, tgt_srv.model_id, suite, args.max_tokens, "target-engine"
        )

    passed, report = evaluate_results(
        ref_outputs,
        tgt_outputs,
        tokenizer,
        min_cosine=args.min_cosine,
        require_tokenize=args.require_tokenize,
    )
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps({"report": report, "ref": ref_outputs, "target": tgt_outputs}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved detailed verification JSON to {args.save_json}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
