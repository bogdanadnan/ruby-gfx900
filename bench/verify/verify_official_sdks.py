#!/usr/bin/env python3
"""Independent client-side speed & correctness verifier using ONLY official SDKs.

Uses:
  - Official `openai` Python SDK    (POST /v1/chat/completions, stream=True)
  - Official `anthropic` Python SDK (POST /v1/messages, stream=True)

Never relies on server-reported tok/s:
  - TTFT is measured on the client wall clock from request dispatch until the
    FIRST non-empty text/thinking/tool delta arrives (ignoring empty role frames).
  - Decode tok/s is measured strictly on the client wall clock as:
      (output_tokens - 1) / (t_last_token - t_first_token)
    with end-to-end throughput also recorded alongside usage token counts and
    greedy output SHA-256 digests.

Usage:
  python3 bench/verify/verify_official_sdks.py \
      --base-url http://127.0.0.1:10006 \
      --model qwen4-35b-a3b-q4 \
      --runs 3 \
      --out bench/verification/sdk_verify.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import openai


def build_sample_module() -> str:
    """Deterministic ~220-line Python module used for edit-acceleration tests."""
    return '''"""Asynchronous task scheduler with priority queues and backoff."""

from __future__ import annotations

import asyncio
import heapq
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class TaskState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(order=True)
class ScheduledItem:
    run_at: float
    priority: int
    seq: int
    task_id: str = field(compare=False)


@dataclass
class TaskRecord:
    task_id: str
    fn: Callable[[], Awaitable[Any]]
    priority: int = 10
    max_retries: int = 3
    base_delay: float = 0.25
    max_delay: float = 10.0
    timeout: Optional[float] = 30.0
    attempts: int = 0
    state: TaskState = TaskState.PENDING
    result: Any = None
    last_error: Optional[str] = None
    created_at: float = field(default_factory=time.monotonic)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


class SchedulerMetrics:
    def __init__(self) -> None:
        self.submitted = 0
        self.completed = 0
        self.failed = 0
        self.retried = 0
        self.cancelled = 0
        self.total_latency_s = 0.0

    def snapshot(self) -> Dict[str, Any]:
        avg = (self.total_latency_s / self.completed) if self.completed else 0.0
        return {
            "submitted": self.submitted,
            "completed": self.completed,
            "failed": self.failed,
            "retried": self.retried,
            "cancelled": self.cancelled,
            "avg_latency_s": round(avg, 6),
        }


class AsyncTaskScheduler:
    """Bounded-concurrency asyncio scheduler with exponential retry backoff."""

    def __init__(self, concurrency: int = 4, poll_interval: float = 0.05) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self._concurrency = concurrency
        self._poll_interval = poll_interval
        self._heap: List[ScheduledItem] = []
        self._records: Dict[str, TaskRecord] = {}
        self._seq = 0
        self._running = False
        self._workers: List[asyncio.Task[None]] = []
        self._wake = asyncio.Event()
        self._lock = asyncio.Lock()
        self.metrics = SchedulerMetrics()

    async def submit(
        self,
        task_id: str,
        fn: Callable[[], Awaitable[Any]],
        *,
        priority: int = 10,
        delay: float = 0.0,
        max_retries: int = 3,
        timeout: Optional[float] = 30.0,
    ) -> TaskRecord:
        async with self._lock:
            if task_id in self._records and self._records[task_id].state in (
                TaskState.PENDING,
                TaskState.RUNNING,
            ):
                raise ValueError(f"task {task_id!r} is already active")
            rec = TaskRecord(
                task_id=task_id,
                fn=fn,
                priority=priority,
                max_retries=max_retries,
                timeout=timeout,
            )
            self._records[task_id] = rec
            self._seq += 1
            item = ScheduledItem(
                run_at=time.monotonic() + max(0.0, delay),
                priority=priority,
                seq=self._seq,
                task_id=task_id,
            )
            heapq.heappush(self._heap, item)
            self.metrics.submitted += 1
            self._wake.set()
            return rec

    async def cancel(self, task_id: str) -> bool:
        async with self._lock:
            rec = self._records.get(task_id)
            if rec is None or rec.state != TaskState.PENDING:
                return False
            rec.state = TaskState.CANCELLED
            rec.finished_at = time.monotonic()
            self.metrics.cancelled += 1
            return True

    def get_record(self, task_id: str) -> Optional[TaskRecord]:
        return self._records.get(task_id)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker_loop(idx), name=f"sched-worker-{idx}")
            for idx in range(self._concurrency)
        ]

    async def stop(self, drain: bool = True) -> None:
        self._running = False
        self._wake.set()
        if not drain:
            for w in self._workers:
                w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def _pop_ready(self) -> Optional[TaskRecord]:
        async with self._lock:
            now = time.monotonic()
            while self._heap:
                top = self._heap[0]
                rec = self._records.get(top.task_id)
                if rec is None or rec.state != TaskState.PENDING:
                    heapq.heappop(self._heap)
                    continue
                if top.run_at > now:
                    return None
                heapq.heappop(self._heap)
                rec.state = TaskState.RUNNING
                rec.started_at = now
                rec.attempts += 1
                return rec
            return None

    async def _worker_loop(self, worker_id: int) -> None:
        logger.debug("worker %d started", worker_id)
        while self._running or self._heap:
            rec = await self._pop_ready()
            if rec is None:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=self._poll_interval)
                except asyncio.TimeoutError:
                    pass
                continue
            await self._execute(rec)
        logger.debug("worker %d stopped", worker_id)

    async def _execute(self, rec: TaskRecord) -> None:
        start = time.monotonic()
        try:
            coro = rec.fn()
            if rec.timeout is not None:
                rec.result = await asyncio.wait_for(coro, timeout=rec.timeout)
            else:
                rec.result = await coro
            rec.state = TaskState.SUCCEEDED
            rec.finished_at = time.monotonic()
            self.metrics.completed += 1
            self.metrics.total_latency_s += rec.finished_at - start
        except Exception as exc:
            rec.last_error = f"{type(exc).__name__}: {exc}"
            if rec.attempts <= rec.max_retries:
                backoff = min(rec.max_delay, rec.base_delay * (2 ** (rec.attempts - 1)))
                async with self._lock:
                    rec.state = TaskState.PENDING
                    self._seq += 1
                    heapq.heappush(
                        self._heap,
                        ScheduledItem(
                            run_at=time.monotonic() + backoff,
                            priority=rec.priority,
                            seq=self._seq,
                            task_id=rec.task_id,
                        ),
                    )
                    self.metrics.retried += 1
                    self._wake.set()
            else:
                rec.state = TaskState.FAILED
                rec.finished_at = time.monotonic()
                self.metrics.failed += 1
'''


def format_claude_code_read(source: str) -> str:
    """Format file content exactly like Claude Code's Read tool output (`  42→...`)."""
    out = []
    for idx, line in enumerate(source.splitlines(), start=1):
        out.append(f"{idx:6d}\u2192{line}")
    return "\n".join(out)


def load_deep_context(target_chars: int = 58000, repo_dir: Optional[str] = None) -> str:
    """Build ~16K-18K token realistic codebase context from this repo."""
    repo_root = Path(repo_dir).resolve() if repo_dir else Path(__file__).resolve().parents[2]
    chunks: List[str] = []
    total = 0
    candidates = [
        repo_root / "README.md",
        repo_root / "docs" / "writeup.md",
        repo_root / "tools" / "g9-api.h",
        repo_root / "tools" / "g9-api-test.cpp",
        repo_root / "tools" / "g9-kld.cpp",
        repo_root / "tools" / "g9-gen.cpp",
    ]
    for path in candidates:
        if not path.exists():
            continue
        txt = path.read_text(encoding="utf-8", errors="replace")
        chunks.append(f"\n// === FILE: {path.name} ===\n{txt}")
        total += len(chunks[-1])
        if total >= target_chars:
            break
    joined = "".join(chunks)
    if len(joined) < target_chars:
        joined = (joined + "\n") * ((target_chars // max(1, len(joined))) + 1)
    return joined[:target_chars]


def wait_for_thermal_baseline(min_watts: int, max_hbm_c: int = 0, max_wait_s: int = 180) -> Dict[str, Any]:
    """Wait until Linux amdgpu hwmon power1_cap >= min_watts and HBM2 mem temp <= max_hbm_c."""
    if min_watts <= 0 and max_hbm_c <= 0:
        return read_gpu_sensors()
    target_uw = min_watts * 1_000_000
    target_mc = max_hbm_c * 1_000
    caps = sorted(Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/power1_cap"))
    mems = sorted(Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/temp3_input"))
    if not caps and not mems:
        return read_gpu_sensors()
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        cap_ok = True
        if min_watts > 0 and caps:
            vals = []
            for p in caps:
                try:
                    vals.append(int(p.read_text().strip()))
                except Exception:
                    pass
            cap_ok = bool(vals) and min(vals) >= target_uw
        mem_ok = True
        if max_hbm_c > 0 and mems:
            mvals = []
            for p in mems:
                try:
                    mvals.append(int(p.read_text().strip()))
                except Exception:
                    pass
            mem_ok = bool(mvals) and max(mvals) <= target_mc
        if cap_ok and mem_ok:
            break
        time.sleep(3)
    return read_gpu_sensors()


def read_gpu_sensors() -> Dict[str, Any]:
    """Read Linux lm-sensors GPU temps & PPT power if available."""
    try:
        out = subprocess.check_output(["sensors"], text=True, timeout=3)
    except Exception:
        return {}
    cards: Dict[str, Dict[str, str]] = {}
    cur: Optional[str] = None
    for line in out.splitlines():
        if line.startswith("amdgpu-pci-"):
            cur = line.strip()
            cards[cur] = {}
        elif cur and ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            if k == "PPT":
                cards[cur][k] = v.strip()
            elif k in ("edge", "junction", "mem", "sclk", "mclk", "vddgfx"):
                cards[cur][k] = v.strip().split("(")[0].strip()
        elif not line.strip():
            cur = None
    return cards


def run_openai_stream(
    client: openai.OpenAI,
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    extra_params: dict[str, Any] | None = None,
) -> Dict[str, Any]:
    extra_body: Dict[str, Any] = {
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "cache_prompt": False,
    }
    if extra_params:
        extra_body.update(extra_params)

    t0 = time.perf_counter()
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    chunks: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra_body,
    )
    for event in stream:
        if getattr(event, "usage", None) is not None:
            prompt_tokens = event.usage.prompt_tokens or prompt_tokens
            completion_tokens = event.usage.completion_tokens or completion_tokens
        if not event.choices:
            continue
        delta = event.choices[0].delta
        piece = (delta.content or "") + (getattr(delta, "reasoning_content", None) or "")
        if piece:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now
            chunks.append(piece)

    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 1e-9
    decode_tps = (max(completion_tokens - 1, 1) / decode_s) if completion_tokens > 1 else 0.0
    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens > 0 and ttft_s > 0) else 0.0
    e2e_tps = (completion_tokens / (t_end - t0)) if (t_end > t0) else 0.0

    return {
        "sdk": f"openai=={openai.__version__}",
        "endpoint": "/v1/chat/completions",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "output_chars": len(text),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_s": round(decode_s, 4),
        "total_s": round(t_end - t0, 4),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "preview": text[:160].replace("\n", "\\n"),
        "_full_text": text,
    }


def run_anthropic_stream(
    client: anthropic.Anthropic,
    *,
    model: str,
    system: str,
    user_content: str,
    max_tokens: int,
    temperature: float,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    chunks: list[str] = []
    input_tokens = 0
    output_tokens = 0

    with client.messages.stream(
        model=model,
        system=system,
        max_tokens=max_tokens,
        thinking={"type": "disabled"},
        messages=[{"role": "user", "content": user_content}],
        extra_body={"temperature": temperature},
    ) as stream:
        for event in stream:
            etype = getattr(event, "type", "")
            if etype == "message_start":
                usage = getattr(event.message, "usage", None)
                if usage:
                    input_tokens = getattr(usage, "input_tokens", 0) or input_tokens
            elif etype == "content_block_delta":
                delta = event.delta
                piece = getattr(delta, "text", None) or getattr(delta, "thinking", None) or ""
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks.append(piece)
            elif etype == "message_delta":
                usage = getattr(event, "usage", None)
                if usage:
                    output_tokens = getattr(usage, "output_tokens", 0) or output_tokens

    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 1e-9
    decode_tps = (max(output_tokens - 1, 1) / decode_s) if output_tokens > 1 else 0.0
    prefill_tps = (input_tokens / ttft_s) if (input_tokens > 0 and ttft_s > 0) else 0.0
    e2e_tps = (output_tokens / (t_end - t0)) if (t_end > t0) else 0.0

    return {
        "sdk": f"anthropic=={anthropic.__version__}",
        "endpoint": "/v1/messages",
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "output_chars": len(text),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_s": round(decode_s, 4),
        "total_s": round(t_end - t0, 4),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "preview": text[:160].replace("\n", "\\n"),
        "_full_text": text,
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    d_vals = [r["decode_tps"] for r in runs]
    p_vals = [r["prefill_tps"] for r in runs]
    ttft_vals = [r["ttft_ms"] for r in runs]
    out_toks = [r["completion_tokens"] for r in runs]
    in_toks = [r["prompt_tokens"] for r in runs]
    shas = sorted({r["sha256"] for r in runs})
    return {
        "runs": len(runs),
        "sdk": runs[0]["sdk"],
        "endpoint": runs[0]["endpoint"],
        "prompt_tokens": int(round(statistics.mean(in_toks))),
        "completion_tokens_mean": round(statistics.mean(out_toks), 1),
        "decode_tps_mean": round(statistics.mean(d_vals), 2),
        "decode_tps_std": round(statistics.stdev(d_vals), 2) if len(d_vals) > 1 else 0.0,
        "decode_tps_min": round(min(d_vals), 2),
        "decode_tps_max": round(max(d_vals), 2),
        "prefill_tps_mean": round(statistics.mean(p_vals), 2),
        "ttft_ms_mean": round(statistics.mean(ttft_vals), 2),
        "unique_shas": shas,
        "raw_runs": runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:10006")
    ap.add_argument("--model", default="qwen4-35b-a3b-q4")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--repo-dir", default="")
    ap.add_argument("--wait-cap-watts", type=int, default=0,
                    help="Wait between workloads until GPU power1_cap >= N watts (e.g. 250)")
    ap.add_argument("--wait-hbm-c", type=int, default=0,
                    help="Wait before each run until HBM2 mem temp (temp3_input) <= N °C (e.g. 52)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    oai = openai.OpenAI(base_url=f"{base}/v1", api_key="local-verify")
    ant = anthropic.Anthropic(base_url=base, api_key="local-verify")

    sample_src = build_sample_module()
    numbered_src = format_claude_code_read(sample_src)
    deep_ctx = load_deep_context(58000, repo_dir=args.repo_dir or None)

    workloads = [
        (
            "cold_code_greedy",
            "Cold greedy code generation (OpenAI SDK, temp=0)",
            lambda idx: run_openai_stream(
                oai,
                model=args.model,
                messages=[
                    {"role": "system", "content": "You are a senior systems programmer. Output clean Python code only."},
                    {
                        "role": "user",
                        "content": (
                            f"[run {idx}] Implement a complete thread-safe LRU cache with TTL expiration, "
                            "size limits, hit/miss statistics, background eviction, and unit tests in Python."
                        ),
                    },
                ],
                max_tokens=512,
                temperature=0.0,
                enable_thinking=False,
            ),
        ),
        (
            "cold_code_sampled",
            "Cold sampled code generation (OpenAI SDK, temp=1.0, top_p=0.95, top_k=20)",
            lambda idx: run_openai_stream(
                oai,
                model=args.model,
                messages=[
                    {"role": "system", "content": "You are a senior systems programmer. Output clean Python code only."},
                    {
                        "role": "user",
                        "content": (
                            f"[run {idx}] Implement a complete HTTP/1.1 connection pool with keep-alive, "
                            "per-host limits, retry with jitter, and unit tests in Python."
                        ),
                    },
                ],
                max_tokens=512,
                temperature=1.0,
                enable_thinking=False,
                extra_params={"top_p": 0.95, "top_k": 20, "seed": 42 + idx},
            ),
        ),
        (
            "reasoning_sampled",
            "Sampled reasoning / thinking (OpenAI SDK, temp=1.0, thinking=on)",
            lambda idx: run_openai_stream(
                oai,
                model=args.model,
                messages=[
                    {"role": "system", "content": "Think carefully step by step before giving the final answer."},
                    {
                        "role": "user",
                        "content": (
                            f"[run {idx}] Design a lock-free ring buffer for single-producer single-consumer "
                            "GPU-to-CPU telemetry transfer. Analyze memory ordering (acquire/release), "
                            "false sharing on 64-byte cache lines, and wrap-around edge cases."
                        ),
                    },
                ],
                max_tokens=512,
                temperature=1.0,
                enable_thinking=True,
                extra_params={"top_p": 0.95, "top_k": 20, "seed": 100 + idx},
            ),
        ),
        (
            "claude_code_read_write",
            "Claude Code Read->Write numbered-line edit (Anthropic SDK /v1/messages, G9_LOOKUP_STRIP=1)",
            lambda idx: run_anthropic_stream(
                ant,
                model=args.model,
                system=(
                    "You are Claude Code editing a file after calling the Read tool. "
                    "Return ONLY the complete updated Python file without line numbers or markdown fences."
                ),
                user_content=(
                    f"Tool result from Read(file_path='scheduler.py', request_id={idx}):\n"
                    f"{numbered_src}\n\n"
                    "Update `scheduler.py` with two targeted changes:\n"
                    "1. In `TaskRecord`, change default `max_retries` from `3` to `5` and `base_delay` from `0.25` to `0.5`.\n"
                    "2. In `SchedulerMetrics.snapshot()`, also include `\"active_ratio\": round(self.completed / max(1, self.submitted), 4)`.\n"
                    "Keep every other line verbatim and output the complete updated file (no line numbers)."
                ),
                max_tokens=1600,
                temperature=0.0,
            ),
        ),
        (
            "plain_file_edit",
            "Plain unnumbered file edit (Anthropic SDK /v1/messages)",
            lambda idx: run_anthropic_stream(
                ant,
                model=args.model,
                system=(
                    "You are a code editor. Return ONLY the complete updated Python file "
                    "with no markdown fences and no commentary."
                ),
                user_content=(
                    f"Current file `scheduler.py` (revision {idx}):\n"
                    f"{sample_src}\n\n"
                    "Update `scheduler.py` with two targeted changes:\n"
                    "1. In `TaskRecord`, change default `max_retries` from `3` to `5` and `base_delay` from `0.25` to `0.5`.\n"
                    "2. In `SchedulerMetrics.snapshot()`, also include `\"active_ratio\": round(self.completed / max(1, self.submitted), 4)`.\n"
                    "Keep every other line verbatim and output the complete updated file."
                ),
                max_tokens=1600,
                temperature=0.0,
            ),
        ),
        (
            "deep_ctx_16k_decode",
            "Deep context (~16K prompt) prefill + cold decode (OpenAI SDK, G9_KV_HOST=1)",
            lambda idx: run_openai_stream(
                oai,
                model=args.model,
                messages=[
                    {"role": "system", "content": "You are a senior GPU kernel engineer."},
                    {
                        "role": "user",
                        "content": (
                            f"[unique_run_salt={idx}_{int(time.time())}]\n"
                            f"{deep_ctx}\n\n"
                            "Based on the codebase above, write a concise 25-line technical summary and "
                            "a new Python benchmark helper function to validate `/v1/messages` streaming latency."
                        ),
                    },
                ],
                max_tokens=384,
                temperature=0.0,
                enable_thinking=False,
            ),
        ),
    ]

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "openai_version": openai.__version__,
        "anthropic_version": anthropic.__version__,
        "base_url": base,
        "model": args.model,
        "runs_per_workload": args.runs,
        "sensors_before": read_gpu_sensors(),
        "workloads": {},
    }

    print(
        f"Official SDK Independent Client-Side Verifier | "
        f"openai=={openai.__version__} | anthropic=={anthropic.__version__}",
        flush=True,
    )
    print(f"Target: {base} | Model: {args.model} | Runs: {args.runs}\n", flush=True)
    print(
        f"{'Workload':<26} {'SDK / Route':<26} {'Prompt':>7} {'Out':>6} "
        f"{'TTFT(ms)':>9} {'Prefill':>9} {'Decode (tok/s)':>18}",
        flush=True,
    )
    print("-" * 108, flush=True)

    for key, desc, fn in workloads:
        sensors_before = wait_for_thermal_baseline(args.wait_cap_watts, args.wait_hbm_c)
        runs = []
        edit_checks = []
        for i in range(1, args.runs + 1):
            if i > 1 and args.wait_hbm_c > 0:
                wait_for_thermal_baseline(args.wait_cap_watts, args.wait_hbm_c)
            r = fn(i)
            full_text = r.pop("_full_text", "")
            if key in ("claude_code_read_write", "plain_file_edit"):
                import ast
                cleaned = full_text.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    cleaned = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
                ast_ok = False
                try:
                    ast.parse(cleaned)
                    ast_ok = True
                except SyntaxError:
                    ast_ok = False
                has_edits = (
                    "max_retries: int = 5" in cleaned
                    and "base_delay: float = 0.5" in cleaned
                    and "active_ratio" in cleaned
                    and "\u2192" not in cleaned
                )
                r["ast_valid"] = ast_ok
                r["edits_verified"] = has_edits
                edit_checks.append(ast_ok and has_edits)
            runs.append(r)
        s = summarize(runs)
        if edit_checks:
            s["all_edits_valid_python"] = all(edit_checks)
        s["description"] = desc
        s["sensors_before"] = sensors_before
        s["sensors_after"] = read_gpu_sensors()
        report["workloads"][key] = s
        extra = ""
        if edit_checks:
            extra = "  [AST+edits PASS]" if all(edit_checks) else "  [AST+edits CHECK]"
        print(
            f"{key:<26} {s['sdk'].split('==')[0]+' '+s['endpoint']:<26} "
            f"{s['prompt_tokens']:>7d} {s['completion_tokens_mean']:>6.0f} "
            f"{s['ttft_ms_mean']:>9.1f} {s['prefill_tps_mean']:>7.1f}/s "
            f"{s['decode_tps_mean']:>7.2f} ± {s['decode_tps_std']:<5.2f} tok/s{extra}",
            flush=True,
        )

    report["sensors_after_all"] = read_gpu_sensors()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved full JSON report to {args.out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
