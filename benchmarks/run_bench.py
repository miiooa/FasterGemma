#!/usr/bin/env python3
"""Reusable LLM server benchmark harness wrapping llama-benchy.

Starts a target OpenAI-compatible server, waits for GET /v1/models HTTP 200,
runs `uv run llama-benchy`, captures structured metrics + raw output + coherence
status, and always cleanly terminates the server process group.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_server_cmd(cmd_str: Optional[str], extra_cmd: list[str]) -> list[str]:
    if cmd_str and extra_cmd:
        raise ValueError("Provide either --cmd or command args after '--', not both.")
    if cmd_str:
        return shlex.split(cmd_str)
    if extra_cmd:
        if extra_cmd[0] == "--":
            extra_cmd = extra_cmd[1:]
        if extra_cmd:
            return extra_cmd
    raise ValueError("Server command is required via --cmd '...' or '-- <binary> <args>'.")


def _read_tail(path: Path, max_bytes: int = 8192) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _wait_for_server(
    base_url: str,
    proc: subprocess.Popen[Any],
    log_path: Path,
    timeout_s: float,
) -> tuple[float, Optional[str]]:
    models_url = f"{base_url.rstrip('/')}/models"
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    last_err: Optional[str] = None

    while time.perf_counter() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _read_tail(log_path)
            raise RuntimeError(
                f"Server exited early with code {rc} before becoming ready.\n"
                f"--- Server log tail ---\n{tail}"
            )
        try:
            with urlopen(models_url, timeout=2.0) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    detected_model: Optional[str] = None
                    try:
                        payload = json.loads(body)
                        data = payload.get("data") or []
                        if data and isinstance(data[0], dict):
                            detected_model = data[0].get("id")
                    except json.JSONDecodeError:
                        pass
                    return time.perf_counter() - t0, detected_model
                last_err = f"HTTP {resp.status}"
        except (HTTPError, URLError, OSError, TimeoutError) as e:
            last_err = str(e)
        time.sleep(0.25)

    tail = _read_tail(log_path)
    raise TimeoutError(
        f"Server did not respond HTTP 200 at {models_url} within {timeout_s:.0f}s "
        f"(last error: {last_err}).\n--- Server log tail ---\n{tail}"
    )


def _terminate_process_group(proc: subprocess.Popen[Any], grace_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.perf_counter() + grace_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.1)

    if proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def _parse_coherence(stdout: str, skip_coherence: bool) -> tuple[str, str]:
    if skip_coherence or "Skipping coherence test" in stdout:
        return "SKIPPED", ""
    if "Coherence test PASSED" in stdout:
        return "PASS", "Coherence test PASSED."
    m = re.search(r"Coherence test FAILED[^\n]*", stdout)
    if m:
        return "FAIL", m.group(0)
    return "UNKNOWN", ""


def _fmt_metric(metric: Optional[dict[str, Any]]) -> str:
    if not metric or metric.get("mean") is None:
        return ""
    return f"{metric['mean']:.2f} ± {metric.get('std', 0.0):.2f}"


def _build_table(benchy_json: Optional[dict[str, Any]], model_label: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if not benchy_json:
        return "No benchmark results collected.", {}, {}

    runs = benchy_json.get("benchmarks") or []
    table_lines = [
        "| model | test | t/s | peak t/s | ttfr (ms) | est_ppt (ms) | e2e_ttft (ms) |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    tests: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    for run in runs:
        depth = int(run.get("context_size", 0))
        pp = int(run.get("prompt_size", 0))
        tg = int(run.get("response_size", 0))
        is_ctx = bool(run.get("is_context_prefill_phase", False))
        d_suffix = f" @ d{depth}" if depth > 0 else ""

        pp_m = run.get("pp_throughput")
        tg_m = run.get("tg_throughput")
        peak_m = run.get("peak_throughput")
        ttfr_m = run.get("ttfr")
        est_ppt_m = run.get("est_ppt")
        e2e_ttft_m = run.get("e2e_ttft")

        if pp_m:
            tname = f"ctx_pp @ d{depth}" if is_ctx else f"pp{pp}{d_suffix}"
            table_lines.append(
                f"| {model_label} | {tname} | {_fmt_metric(pp_m)} |  | "
                f"{_fmt_metric(ttfr_m)} | {_fmt_metric(est_ppt_m)} | {_fmt_metric(e2e_ttft_m)} |"
            )
            key = f"ctx_pp_d{depth}" if is_ctx else (f"d{depth}_pp{pp}" if depth > 0 else f"pp{pp}")
            tests[key] = {
                "test_name": tname,
                "prompt_size": pp,
                "response_size": tg,
                "context_size": depth,
                "t_s": pp_m,
                "ttfr_ms": ttfr_m,
                "est_ppt_ms": est_ppt_m,
                "e2e_ttft_ms": e2e_ttft_m,
            }
            if not is_ctx:
                if depth == 0 and pp in (512, 2048):
                    summary[f"pp{pp}"] = pp_m["mean"]
                    summary[f"pp{pp}_std"] = pp_m["std"]
                    if ttfr_m:
                        summary[f"pp{pp}_ttfr_ms"] = ttfr_m["mean"]
                    if est_ppt_m:
                        summary[f"pp{pp}_est_ppt_ms"] = est_ppt_m["mean"]
                    if e2e_ttft_m:
                        summary[f"pp{pp}_e2e_ttft_ms"] = e2e_ttft_m["mean"]
                elif depth > 0:
                    summary[f"d{depth}_pp{pp}"] = pp_m["mean"]
                    summary[f"d{depth}_pp{pp}_std"] = pp_m["std"]
                    summary[f"d{depth}_pp"] = pp_m["mean"]
                    summary[f"d{depth}_pp_std"] = pp_m["std"]
                    if ttfr_m:
                        summary[f"d{depth}_pp{pp}_ttfr_ms"] = ttfr_m["mean"]
                    if est_ppt_m:
                        summary[f"d{depth}_pp{pp}_est_ppt_ms"] = est_ppt_m["mean"]
                    if e2e_ttft_m:
                        summary[f"d{depth}_pp{pp}_e2e_ttft_ms"] = e2e_ttft_m["mean"]

        if tg_m or peak_m:
            tname = f"ctx_tg @ d{depth}" if is_ctx else f"tg{tg}{d_suffix}"
            table_lines.append(
                f"| {model_label} | {tname} | {_fmt_metric(tg_m)} | {_fmt_metric(peak_m)} |  |  |  |"
            )
            key = f"ctx_tg_d{depth}" if is_ctx else (f"d{depth}_tg{tg}_pp{pp}" if depth > 0 else f"tg{tg}_pp{pp}")
            tests[key] = {
                "test_name": tname,
                "prompt_size": pp,
                "response_size": tg,
                "context_size": depth,
                "t_s": tg_m,
                "peak_t_s": peak_m,
            }
            if not is_ctx and tg_m:
                if depth == 0:
                    # Keep the first (usually pp512) and per-pp value
                    summary.setdefault(f"tg{tg}", tg_m["mean"])
                    summary.setdefault(f"tg{tg}_std", tg_m["std"])
                    summary[f"tg{tg}_pp{pp}"] = tg_m["mean"]
                    summary[f"tg{tg}_pp{pp}_std"] = tg_m["std"]
                    if peak_m:
                        summary.setdefault(f"tg{tg}_peak", peak_m["mean"])
                        summary[f"tg{tg}_pp{pp}_peak"] = peak_m["mean"]
                else:
                    summary.setdefault(f"d{depth}_tg{tg}", tg_m["mean"])
                    summary.setdefault(f"d{depth}_tg{tg}_std", tg_m["std"])
                    summary[f"d{depth}_tg{tg}_pp{pp}"] = tg_m["mean"]
                    summary[f"d{depth}_tg"] = tg_m["mean"]
                    summary[f"d{depth}_tg_std"] = tg_m["std"]
                    if peak_m:
                        summary[f"d{depth}_tg{tg}_pp{pp}_peak"] = peak_m["mean"]

    # Convenience top-level ttfr / est_ppt / e2e_ttft from pp512 (or first pp test)
    pp_tests = [v for k, v in tests.items() if "est_ppt_ms" in v and v["est_ppt_ms"]]
    if pp_tests:
        ref = tests.get("pp512") or pp_tests[0]
        if ref.get("ttfr_ms"):
            summary["ttfr_ms"] = ref["ttfr_ms"]["mean"]
        if ref.get("est_ppt_ms"):
            summary["est_ppt_ms"] = ref["est_ppt_ms"]["mean"]
        if ref.get("e2e_ttft_ms"):
            summary["e2e_ttft_ms"] = ref["e2e_ttft_ms"]["mean"]

    raw_table = "\n".join(table_lines)
    return raw_table, tests, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Start an LLM server and benchmark it with llama-benchy.")
    parser.add_argument("--name", required=True, help="Benchmark run identifier")
    parser.add_argument("--cmd", default=None, help="Server command string (shell-split)")
    parser.add_argument("--port", type=int, default=18080, help="Server port (default: 18080)")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--model-label", default=None, help="Label for reporting")
    parser.add_argument("--tokenizer", default="models/tokenizer", help="Local tokenizer path")
    parser.add_argument("--pp", type=int, nargs="+", default=[512, 2048], help="Prompt sizes")
    parser.add_argument("--tg", type=int, nargs="+", default=[128], help="Generation token counts")
    parser.add_argument("--depth", type=int, nargs="+", default=[0, 1024], help="Context depths")
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per test")
    parser.add_argument("--warmup-runs", type=int, default=None, help="Optional warmup runs per test shape")
    parser.add_argument("--no-cache", action="store_true", help="Pass --no-cache to llama-benchy")
    parser.add_argument("--exact-tg", action="store_true", help="Pass --exact-tg to llama-benchy")
    parser.add_argument("--skip-coherence", action="store_true", help="Pass --skip-coherence to llama-benchy")
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="Server startup timeout in seconds")
    parser.add_argument("--bench-timeout", type=float, default=1800.0, help="llama-benchy timeout in seconds")
    parser.add_argument("--save-json", default=None, help="Output path for structured JSON result")
    parser.add_argument("server_args", nargs=argparse.REMAINDER, help="Server command after '--'")

    args = parser.parse_args()
    server_cmd = _parse_server_cmd(args.cmd, args.server_args)
    base_url = f"http://{args.host}:{args.port}/v1"

    print(f"=== [{args.name}] ===", flush=True)
    print(f"Server cmd : {' '.join(shlex.quote(c) for c in server_cmd)}", flush=True)
    print(f"Config     : pp={args.pp} tg={args.tg} depth={args.depth} runs={args.runs}", flush=True)

    wall_t0 = time.perf_counter()
    server_log_fd, server_log_name = tempfile.mkstemp(prefix=f"server_{args.name}_", suffix=".log")
    os.close(server_log_fd)
    server_log_path = Path(server_log_name)

    bench_tmp_fd, bench_tmp_name = tempfile.mkstemp(prefix=f"benchy_{args.name}_", suffix=".json")
    os.close(bench_tmp_fd)
    bench_tmp_path = Path(bench_tmp_name)

    proc: Optional[subprocess.Popen[Any]] = None
    benchy_json: Optional[dict[str, Any]] = None
    raw_stdout = ""
    raw_stderr = ""
    benchy_rc = -1
    startup_s = 0.0
    detected_model: Optional[str] = None
    coherence_status = "UNKNOWN"
    coherence_detail = ""
    error_msg: Optional[str] = None

    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")

    try:
        with server_log_path.open("wb") as log_file:
            proc = subprocess.Popen(
                server_cmd,
                cwd=str(REPO_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )

        startup_s, detected_model = _wait_for_server(base_url, proc, server_log_path, args.startup_timeout)
        print(f"Server ready in {startup_s:.2f}s (model id: {detected_model})", flush=True)

        bench_cmd = [
            "uv",
            "run",
            "llama-benchy",
            "--base-url",
            base_url,
            "--tokenizer",
            args.tokenizer,
            "--pp",
            *[str(x) for x in args.pp],
            "--tg",
            *[str(x) for x in args.tg],
            "--depth",
            *[str(x) for x in args.depth],
            "--runs",
            str(args.runs),
            "--latency-mode",
            "api",
            "--format",
            "json",
            "--save-result",
            str(bench_tmp_path),
        ]
        if args.warmup_runs is not None:
            bench_cmd.extend(["--warmup-runs", str(args.warmup_runs)])
        if args.no_cache:
            bench_cmd.append("--no-cache")
        if args.exact_tg:
            bench_cmd.append("--exact-tg")
        if args.skip_coherence:
            bench_cmd.append("--skip-coherence")

        print(f"Running    : {' '.join(shlex.quote(c) for c in bench_cmd)}", flush=True)
        b_res = subprocess.run(
            bench_cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=args.bench_timeout,
            env=env,
        )
        benchy_rc = b_res.returncode
        raw_stdout = b_res.stdout or ""
        raw_stderr = b_res.stderr or ""
        if raw_stdout:
            print(raw_stdout, end="" if raw_stdout.endswith("\n") else "\n", flush=True)
        if raw_stderr:
            print(raw_stderr, file=sys.stderr, end="" if raw_stderr.endswith("\n") else "\n", flush=True)

        coherence_status, coherence_detail = _parse_coherence(raw_stdout, args.skip_coherence)

        if bench_tmp_path.exists() and bench_tmp_path.stat().st_size > 0:
            try:
                benchy_json = json.loads(bench_tmp_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                error_msg = f"Failed to parse llama-benchy JSON: {e}"
        elif benchy_rc != 0:
            error_msg = f"llama-benchy exited with code {benchy_rc}"
    except Exception as e:
        error_msg = str(e)
        print(f"ERROR: {error_msg}", file=sys.stderr, flush=True)
    finally:
        if proc is not None:
            _terminate_process_group(proc)
        # Clean up temp files (keep server log tail if there was an error)
        server_tail = _read_tail(server_log_path, max_bytes=4096) if error_msg else ""
        try:
            bench_tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            server_log_path.unlink(missing_ok=True)
        except OSError:
            pass

    wall_time_s = time.perf_counter() - wall_t0
    model_label = args.model_label or detected_model or args.name
    raw_table, tests, summary = _build_table(benchy_json, model_label)

    result: dict[str, Any] = {
        "name": args.name,
        "model_label": model_label,
        "detected_model": detected_model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "server_cmd": server_cmd,
        "config": {
            "host": args.host,
            "port": args.port,
            "tokenizer": args.tokenizer,
            "pp": args.pp,
            "tg": args.tg,
            "depth": args.depth,
            "runs": args.runs,
            "warmup_runs": args.warmup_runs,
            "no_cache": args.no_cache,
            "exact_tg": args.exact_tg,
            "skip_coherence": args.skip_coherence,
        },
        "startup_s": round(startup_s, 3),
        "wall_time_s": round(wall_time_s, 3),
        "returncode": benchy_rc,
        "latency_ms": benchy_json.get("latency_ms") if benchy_json else None,
        "coherence": coherence_status,
        "coherence_detail": coherence_detail,
        "summary": summary,
        "tests": tests,
        "raw_table": raw_table,
        "raw_stdout": raw_stdout,
        "raw_stderr": raw_stderr,
        "benchy_json": benchy_json,
        "error": error_msg,
    }
    if server_tail:
        result["server_log_tail"] = server_tail

    print("\n" + raw_table, flush=True)
    print(
        f"Coherence: {coherence_status} | Startup: {startup_s:.2f}s | Wall: {wall_time_s:.2f}s | RC: {benchy_rc}",
        flush=True,
    )

    if args.save_json:
        out_path = Path(args.save_json)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved JSON to {out_path}", flush=True)

    return 0 if (error_msg is None and benchy_rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
