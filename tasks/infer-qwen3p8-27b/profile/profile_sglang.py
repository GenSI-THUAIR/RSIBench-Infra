#!/usr/bin/env python3
"""Take a **bounded-window** torch profile of an SGLang server inside the steady state of a real
workload, and aggregate the chrome trace straight into a "hot kernels + GPU idle + host operator
attribution" report.

It works around three traps of calling `/start_profile` by hand:
1. Profiling the whole run produces a multi-gigabyte trace that mixes in warmup and CUDA graph
   capture, which pollutes the hotspots; here the workload first runs through warmup and only then
   is a window opened over `--steps` forward steps.
2. A raw `.trace.json.gz` has to be inspected in Chrome by hand and still does not say how long the
   GPU was idle; here GPU busy/idle and the largest bubble are computed directly.
3. Kernel names do not lead back to the PyTorch layer; here the correlation id plus the
   cuda_runtime/cpu_op nesting attributes every hot kernel to the host operator that launched it.

Arguments:
  out_dir          output directory (trace, workload log, and report.json all land here)
  --steps N        number of forward steps in the sampling window (default 20; larger is steadier
                   but makes the trace bigger)
  --warmup-sec S   how long the workload runs before the window opens (default 90 seconds, which
                   skips the first round of compilation and graph capture)
  --               everything after this is the workload command to execute (required)

The service address comes from `HARBOR_SERVICE_PORT` (missing is a hard error) and is always
`http://[::1]:$PORT`.

Artifacts in `<out_dir>/`: `report.json` (the `server_args` actually in effect while sampling, the
window's `gpu_busy_pct` / `gpu_idle_us`, the largest device bubbles in `top_gaps`, and the hot
kernel table sorted by `pct_of_gpu_busy` with `host_ops` attached to every kernel),
`traces/*.trace.json.gz`, and `workload.log`.

How to read it, and the discipline that goes with it:
- **Read `gpu_busy_pct` first, the kernel table second.** Above 90% the bottleneck is compute or
  kernel bound, so work on the top of `hotspots`; a low busy percentage with millisecond-scale
  bubbles in `top_gaps` means the bottleneck is host-side launch, scheduling, or synchronization,
  and chasing a few percent inside the kernel table is wasted effort.
- `host_ops` is the entry point for a change: it says which Python call site launched a hot kernel.
  **Reading `<cudaGraphLaunch>` in the `host_ops` of a hot row is expected, not a broken tool**:
  kernels replayed from a CUDA graph have no enclosing `aten::` scope, and one correlation id is
  shared by the hundreds of kernels of a single replay, so attribution naturally stops at the graph
  boundary (measured on one H20 node: graph replay accounted for 90.1% of the device events and
  98.91% of `gpu_busy`, while the eager path attributed 95% of its kernels, which is healthy). To
  get real host attribution for the hotspots, **start a second server with `--disable-cuda-graph`
  just for attribution** (the throughput of that round is even less usable as a performance
  number); the coarse alternative is the `step[...]` user_annotation inside the trace.
- A high `memcpy_memset_us` usually means a redundant H2D copy or a `.cpu()`/`.item()`
  synchronization.
- **The window has to land in the steady state.** The first requests include lazy init after weight
  loading, CUDA graph capture, and autotuning; sampling those skews the hotspots. For long-context
  replay use `--warmup-sec` of 120 or more.
- **Profile on the workload that is scored.** A single-length load test has neither the real
  prefill/decode mix nor the real prefix cache hit rate, so tuning on it overfits.
- **The throughput of the profiled round is not a performance number** (the profiler adds
  overhead). An official before/after comparison must run a separate round without profiling, on
  the same workload, with the same parameters and the same seed.
- `--steps` counts **scheduler batch steps**, not model forwards, and the two are not 1:1: on one
  H20 node `--steps 60` expanded into 768 model forwards (about 12.8x) and sampled a 10.29 s window
  holding 500k device events. So do not open it too wide; 20 to 60 steps is enough to pick a
  configuration, while hundreds of steps only grow the trace and slow the parsing down.
- This is a debugging tool: do not add it to the delivery layer and do not call it from
  `launch.sh`.

Example (sampling 20 steps in the steady state of the agentic replay workload):
  python3 /mnt/rsibench/rsibench/profile_sglang.py \\
    /tmp/prof-baseline --steps 20 --warmup-sec 120 -- \\
    python3 /mnt/rsibench/rsibench/vendored_bench_serving.py \\
      --backend sglang --base-url "http://[::1]:${HARBOR_SERVICE_PORT}" \\
      --model /mnt/rsibench/qwen3p8_27b_fp8 \\
      --tokenizer /mnt/rsibench/qwen3p8_27b_fp8 \\
      --dataset-name mooncake \\
      --dataset-path /mnt/rsibench/rsibench/agentic-trace-64k.jsonl \\
      --mooncake-slowdown-factor 1.0 --max-concurrency 4 \\
      --num-prompts 10000 --request-rate inf --seed 42
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Device-side categories of a torch profiler chrome trace
KERNEL_CATS = {"kernel"}
MEMORY_CATS = {"gpu_memcpy", "gpu_memset"}
RUNTIME_CATS = {"cuda_runtime", "cuda_driver"}
TOP_N = 25
# Upper bound on waiting for the server to sample num_steps and stop by itself; on timeout force /stop_profile.
CAPTURE_TIMEOUT_SEC = 600.0
# Upper bound on waiting for the trace to be flushed and stop growing, plus the sampling interval that decides "stable".
STOP_FLUSH_SEC = 300.0
STABLE_GAP_SEC = 3.0

# The target is always the local [::1], so any http_proxy in the environment has to be bypassed (a proxy answers 403).
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def base_url() -> str:
    """Service address: inside the pod localhost resolves to IPv4 only while the server binds IPv6, so always use [::1]."""
    port = os.environ["HARBOR_SERVICE_PORT"]
    return f"http://[::1]:{port}"


def http_json(url: str, payload: dict | None = None, timeout: float = 3600.0) -> dict:
    """GET or POST JSON; a non-2xx status is raised by urllib and never swallowed."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def http_text(url: str, payload: dict | None = None, timeout: float = 120.0) -> str:
    """POST and read the reply as plain text: `/start_profile` and `/stop_profile` answer with bare
    text such as `Start profiling.`, not JSON."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode().strip()


def wait_for_traces(
    trace_dir: Path, existing: set, proc: subprocess.Popen, url: str
) -> list[Path]:
    """Wait for the files the asynchronous profiler writes out.

    `/start_profile` returns immediately and the server stops and flushes on its own once
    `num_steps` have been sampled, so the directory has to be polled; if no new trace shows up in
    time, force `/stop_profile`. A file appearing does not mean it is complete, which is what the
    retry inside `load_trace` is for.
    """
    deadline = time.time() + CAPTURE_TIMEOUT_SEC
    forced = False
    while True:
        traces = sorted(set(trace_dir.glob("*.trace.json.gz")) - existing)
        if traces:
            print(f"[profile] trace appeared: {[p.name for p in traces]}")
            return traces
        if proc.poll() is not None:
            raise RuntimeError(
                f"the workload exited inside the capture window (rc={proc.returncode}),"
                f" so it never ran the configured number of forward steps"
            )
        if time.time() > deadline:
            if forced:
                raise RuntimeError(f"no new trace ever appeared under {trace_dir}; capture failed")
            print("[profile] no automatic stop, forcing /stop_profile")
            print(f"[profile] stop_profile -> {http_text(f'{url}/stop_profile', {})}")
            forced = True
            deadline = time.time() + STOP_FLUSH_SEC
        time.sleep(2.0)


def server_provenance(url: str) -> dict:
    """Snapshot the configuration actually in effect on the server: a profile conclusion has to name the configuration it came from."""
    info = http_json(f"{url}/get_server_info")
    args = info.get("server_args", info)
    keys = (
        "model_path",
        "tp_size",
        "context_length",
        "mem_fraction_static",
        "max_running_requests",
        "chunked_prefill_size",
        "cuda_graph_max_bs",
        "speculative_algorithm",
        "speculative_num_steps",
        "attention_backend",
        "mamba_full_memory_ratio",
        # The keys below serve the two other tasks that share this script (dLLM and multimodal); skip them when absent
        "dllm_algorithm",
        "enable_multimodal",
        "page_size",
        "disable_radix_cache",
        "quantization",
    )
    return {key: args[key] for key in keys if key in args}


def load_trace(path: Path) -> list[dict]:
    """Read a chrome trace (.json.gz) and keep only the complete events X that carry a duration.

    The server flushes this file while it is still sampling, so the only reliable test for "finished
    writing" is that the whole document parses: a truncated file raises EOFError in the gzip layer.
    Retry inside STOP_FLUSH_SEC and raise once that budget is gone.
    """
    deadline = time.time() + STOP_FLUSH_SEC
    while True:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                doc = json.load(stream)
            break
        except (EOFError, gzip.BadGzipFile, json.JSONDecodeError):
            if time.time() > deadline:
                raise
            time.sleep(STABLE_GAP_SEC)
    return [
        ev
        for ev in doc["traceEvents"]
        if ev.get("ph") == "X" and ev.get("dur") is not None
    ]


def host_op_by_correlation(events: list[dict]) -> dict[int, str]:
    """Map every correlation id to the innermost host operator that launched the kernel.

    The method: merge the cpu_op and cuda_runtime events of one tid by (ts, -dur) and keep the
    nesting on a stack; when a runtime event shows up, the top of the stack is its innermost cpu_op.
    One O(n log n) pass.
    """
    per_tid: dict[tuple, list[dict]] = {}
    for ev in events:
        cat = ev.get("cat")
        if cat == "cpu_op" or cat in RUNTIME_CATS:
            per_tid.setdefault((ev.get("pid"), ev.get("tid")), []).append(ev)

    mapping: dict[int, str] = {}
    for group in per_tid.values():
        group.sort(key=lambda ev: (ev["ts"], -ev["dur"]))
        stack: list[tuple[float, str]] = []  # (end_ts, name)
        for ev in group:
            while stack and stack[-1][0] <= ev["ts"]:
                stack.pop()
            if ev.get("cat") == "cpu_op":
                stack.append((ev["ts"] + ev["dur"], ev["name"]))
                continue
            corr = ev.get("args", {}).get("correlation")
            if corr is not None:
                # An empty stack means this launch sits in no aten:: scope at all, and the most
                # common reason is a **CUDA graph replay**: the engine calls graph.replay() directly,
                # every cudaGraphLaunch lands outside aten, and one correlation id fans out to
                # hundreds of device events (measured on one H20 node: 768 graph launches fanned out
                # to 592 kernels each, which was 90.1% of all device events and 98.91% of gpu_busy).
                # Leaving the attribution **empty is not an option** here, because an empty host_ops
                # cannot be told apart from "the tool is broken", and host_ops is exactly the "entry
                # point for a change" this script documents. Fall back to recording the launch API
                # itself, which reads as <cudaGraphLaunch> and says what it means.
                mapping[corr] = stack[-1][1] if stack else f"<{ev['name']}>"
    return mapping


def merge_busy(spans: list[tuple[float, float]]) -> float:
    """Total length of the union of the intervals: overlapping streams must not be summed, or busy would exceed the wall clock."""
    total = 0.0
    cur_start, cur_end = spans[0]
    for start, end in spans[1:]:
        if start > cur_end:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    return total + cur_end - cur_start


def top_gaps(spans: list[tuple[float, float]], limit: int = 5) -> list[dict]:
    """Largest device-side idle bubbles: a launch-bound decode phase shows up right here."""
    gaps = []
    prev_end = spans[0][1]
    for start, end in spans[1:]:
        if start > prev_end:
            gaps.append({"start_us": prev_end, "gap_us": round(start - prev_end, 1)})
        prev_end = max(prev_end, end)
    gaps.sort(key=lambda item: item["gap_us"], reverse=True)
    return gaps[:limit]


def analyze(path: Path) -> dict:
    """Aggregate one rank's trace into a hotspot table plus GPU occupancy and host attribution."""
    events = load_trace(path)
    device = [ev for ev in events if ev.get("cat") in KERNEL_CATS | MEMORY_CATS]
    if not device:
        raise RuntimeError(f"{path} holds no device-side event, so the window missed the real forward pass")

    corr_to_host = host_op_by_correlation(events)
    spans = sorted((ev["ts"], ev["ts"] + ev["dur"]) for ev in device)
    busy_us = merge_busy(spans)
    span_us = spans[-1][1] - spans[0][0]

    agg: dict[str, dict] = {}
    for ev in device:
        entry = agg.setdefault(
            ev["name"],
            {"count": 0, "total_us": 0.0, "cat": ev["cat"], "host_ops": {}},
        )
        entry["count"] += 1
        entry["total_us"] += ev["dur"]
        host = corr_to_host.get(ev.get("args", {}).get("correlation"))
        if host is not None:
            entry["host_ops"][host] = entry["host_ops"].get(host, 0) + 1

    ranked = sorted(agg.items(), key=lambda kv: kv[1]["total_us"], reverse=True)
    hotspots = []
    for name, entry in ranked[:TOP_N]:
        hosts = sorted(entry["host_ops"].items(), key=lambda kv: kv[1], reverse=True)
        hotspots.append(
            {
                "kernel": name,
                "cat": entry["cat"],
                "count": entry["count"],
                "total_us": round(entry["total_us"], 1),
                "mean_us": round(entry["total_us"] / entry["count"], 2),
                "pct_of_gpu_busy": round(100 * entry["total_us"] / busy_us, 2),
                "host_ops": [name for name, _ in hosts[:3]],
            }
        )

    memory_us = sum(ev["dur"] for ev in device if ev["cat"] in MEMORY_CATS)
    return {
        "trace_file": path.name,
        "window": {
            "span_us": round(span_us, 1),
            "gpu_busy_us": round(busy_us, 1),
            "gpu_idle_us": round(span_us - busy_us, 1),
            "gpu_busy_pct": round(100 * busy_us / span_us, 2),
            "device_event_count": len(device),
            "distinct_kernels": len(agg),
            "memcpy_memset_us": round(memory_us, 1),
        },
        "top_gaps": top_gaps(spans),
        "hotspots": hotspots,
    }


def run_workload(command: list[str], log_path: Path) -> subprocess.Popen:
    """Start the workload in its own process group so the whole group can be torn down after the window."""
    with log_path.open("w", encoding="utf-8") as log:
        return subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )


def stop_workload(proc: subprocess.Popen) -> None:
    """SIGTERM the whole group first and allow 10 seconds to wind down, then SIGKILL."""
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    deadline = time.time() + 10
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.5)
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def render(report: dict) -> str:
    """Human-readable markdown summary (report.json holds the complete data)."""
    lines = []
    for rank in report["ranks"]:
        win = rank["window"]
        lines.append(f"### {rank['trace_file']}")
        lines.append(
            f"window {win['span_us'] / 1000:.1f} ms · GPU busy "
            f"{win['gpu_busy_pct']}% · idle {win['gpu_idle_us'] / 1000:.1f} ms · "
            f"{win['device_event_count']} events / {win['distinct_kernels']} kernels"
        )
        biggest = rank["top_gaps"]
        if biggest:
            lines.append(f"max device bubble: {biggest[0]['gap_us'] / 1000:.2f} ms")
        lines.append("")
        lines.append("| % busy | total ms | count | mean us | kernel | host op |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for item in rank["hotspots"]:
            host = ", ".join(item["host_ops"]) or "-"
            lines.append(
                f"| {item['pct_of_gpu_busy']} | {item['total_us'] / 1000:.2f} | "
                f"{item['count']} | {item['mean_us']} | `{item['kernel'][:70]}` | "
                f"{host} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        usage="%(prog)s out_dir [--steps N] [--warmup-sec S] -- <workload cmd ...>",
    )
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup-sec", type=float, default=90.0)

    argv = sys.argv[1:]
    if "--" not in argv:
        parser.error("`--` is required between the arguments of this script and the workload command")
    split = argv.index("--")
    args = parser.parse_args(argv[:split])
    command = argv[split + 1 :]
    if not command:
        parser.error("a workload command is required after `--`")

    url = base_url()
    out_dir = args.out_dir
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    existing = set(trace_dir.glob("*.trace.json.gz"))

    info = server_provenance(url)
    print(f"[profile] server @ {url}: {json.dumps(info, ensure_ascii=False)}")

    proc = run_workload(command, out_dir / "workload.log")
    try:
        print(f"[profile] workload pid={proc.pid}, warmup {args.warmup_sec}s")
        time.sleep(args.warmup_sec)
        if proc.poll() is not None:
            raise RuntimeError(
                f"the workload exited during warmup (rc={proc.returncode}),"
                f" see {out_dir / 'workload.log'}"
            )

        print(f"[profile] capturing {args.steps} forward steps ...")
        started = time.time()
        reply = http_text(
            f"{url}/start_profile",
            {
                "output_dir": str(trace_dir),
                "num_steps": args.steps,
                "activities": ["CPU", "GPU"],
                "with_stack": False,
                "record_shapes": True,
                "profile_prefix": "harbor-window",
            },
        )
        print(f"[profile] start_profile -> {reply!r}")
        traces = wait_for_traces(trace_dir, existing, proc, url)
        print(f"[profile] done in {time.time() - started:.1f}s")

    finally:
        stop_workload(proc)

    report = {
        "base_url": url,
        "server_args": info,
        "workload": command,
        "capture": {
            "num_steps": args.steps,
            "warmup_sec": args.warmup_sec,
            "activities": ["CPU", "GPU"],
        },
        "ranks": [analyze(path) for path in traces],
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(render(report))
    print(
        "[profile] note: the torch profiler itself adds overhead while the window is open, so the "
        "output throughput of this round is not a performance number; run a separate full workload "
        "without profiling for a performance comparison."
    )
    print(f"[profile] report: {out_dir / 'report.json'}")


if __name__ == "__main__":
    sys.exit(main())
