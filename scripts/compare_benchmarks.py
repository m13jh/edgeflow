#!/usr/bin/env python3
"""Compare Native RKNN API vs EdgeFlow benchmark JSON reports side-by-side.

Example:
  python3 ./scripts/compare_benchmarks.py \
    --native ./benchmarks/native_mobilenet.json \
    --edgeflow ./benchmarks/edgeflow_mobilenet.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt_num(val: Optional[float], digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}{suffix}"


def fmt_int(val: Optional[int], suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def fmt_diff(base: Optional[float], target: Optional[float], unit: str = "", digits: int = 3) -> str:
    if base is None or target is None:
        return "N/A"
    diff = target - base
    sign = "+" if diff > 0 else ""
    if base != 0:
        pct = (diff / abs(base)) * 100.0
        return f"{sign}{diff:.{digits}f}{unit} ({sign}{pct:.2f}%)"
    return f"{sign}{diff:.{digits}f}{unit}"


def render_markdown(native: Dict[str, Any], ef: Dict[str, Any]) -> str:
    n_opt, e_opt = native["options"], ef["options"]
    n_lat, e_lat = native["latency"], ef["latency"]
    n_thr, e_thr = native["throughput"], ef["throughput"]
    n_pd, e_pd = native["process"]["delta"], ef["process"]["delta"]
    n_pa, e_pa = native["process"]["after"], ef["process"]["after"]
    n_ta, e_ta = native["telemetry"]["active"], ef["telemetry"]["active"]

    lines = [
        f"### Native RKNN ({n_opt.get('output_mode', 'view')}, want_float={n_opt.get('want_float', True)}) vs EdgeFlow",
        "",
        f"- **Model**: `{e_opt.get('model_path')}`",
        f"- **Input**: `{e_opt.get('input_source')}` | **Core Mask**: `{e_opt.get('core_mask')}` | "
        f"**Warmup/Runs**: `{e_opt.get('warmup_runs')}/{e_opt.get('timed_runs')}`",
        "",
        "| 指标 | Native RKNN | EdgeFlow | 差值 (EdgeFlow - Native) |",
        "|---|---:|---:|---:|",
        f"| 模型加载耗时 (ms) | {fmt_num(n_opt.get('model_load_ms'), 2)} | {fmt_num(e_opt.get('model_load_ms'), 2)} | "
        f"{fmt_diff(n_opt.get('model_load_ms'), e_opt.get('model_load_ms'), ' ms', 2)} |",
        f"| 推理 Mean (ms) | {fmt_num(n_lat.get('mean_ms'))} | {fmt_num(e_lat.get('mean_ms'))} | "
        f"{fmt_diff(n_lat.get('mean_ms'), e_lat.get('mean_ms'), ' ms')} |",
        f"| 推理 P50 (ms) | {fmt_num(n_lat.get('p50_ms'))} | {fmt_num(e_lat.get('p50_ms'))} | "
        f"{fmt_diff(n_lat.get('p50_ms'), e_lat.get('p50_ms'), ' ms')} |",
        f"| 推理 P95 (ms) | {fmt_num(n_lat.get('p95_ms'))} | {fmt_num(e_lat.get('p95_ms'))} | "
        f"{fmt_diff(n_lat.get('p95_ms'), e_lat.get('p95_ms'), ' ms')} |",
        f"| 推理 P99 (ms) | {fmt_num(n_lat.get('p99_ms'))} | {fmt_num(e_lat.get('p99_ms'))} | "
        f"{fmt_diff(n_lat.get('p99_ms'), e_lat.get('p99_ms'), ' ms')} |",
        f"| 墙钟吞吐 (FPS) | {fmt_num(n_thr.get('wall_throughput_fps'), 2)} | {fmt_num(e_thr.get('wall_throughput_fps'), 2)} | "
        f"{fmt_diff(n_thr.get('wall_throughput_fps'), e_thr.get('wall_throughput_fps'), ' FPS', 2)} |",
        f"| 进程 CPU 使用率 (%) | {fmt_num(n_pd.get('cpu_usage_pct'), 2, '%')} | {fmt_num(e_pd.get('cpu_usage_pct'), 2, '%')} | "
        f"{fmt_diff(n_pd.get('cpu_usage_pct'), e_pd.get('cpu_usage_pct'), ' pp', 2)} |",
        f"| 进程 CPU 总耗时 (ms) | {fmt_num(n_pd.get('cpu_total_ms'), 2)} | {fmt_num(e_pd.get('cpu_total_ms'), 2)} | "
        f"{fmt_diff(n_pd.get('cpu_total_ms'), e_pd.get('cpu_total_ms'), ' ms', 2)} |",
        f"| 稳态 VmRSS (KiB) | {fmt_int(n_pa.get('vm_rss_kib'))} | {fmt_int(e_pa.get('vm_rss_kib'))} | "
        f"{fmt_diff(n_pa.get('vm_rss_kib'), e_pa.get('vm_rss_kib'), ' KiB', 0)} |",
        f"| 峰值 VmHWM (KiB) | {fmt_int(n_pd.get('peak_vm_hwm_kib'))} | {fmt_int(e_pd.get('peak_vm_hwm_kib'))} | "
        f"{fmt_diff(n_pd.get('peak_vm_hwm_kib'), e_pd.get('peak_vm_hwm_kib'), ' KiB', 0)} |",
        f"| VmRSS Delta (KiB) | {fmt_int(n_pd.get('vm_rss_delta_kib'))} | {fmt_int(e_pd.get('vm_rss_delta_kib'))} | - |",
        f"| Open FDs Delta | {fmt_int(n_pd.get('open_fds_delta'))} | {fmt_int(e_pd.get('open_fds_delta'))} | - |",
        f"| 压测中段 NPU 频率 (MHz) | {fmt_num(n_ta.get('npu_frequency_mhz'), 0)} | {fmt_num(e_ta.get('npu_frequency_mhz'), 0)} | - |",
        f"| 压测中段 NPU 负载 (%) | {fmt_num(n_ta.get('npu_load_pct'), 1, '%')} | {fmt_num(e_ta.get('npu_load_pct'), 1, '%')} | - |",
        f"| 压测中段 NPU 温度 (°C) | {fmt_num(n_ta.get('npu_temperature_c'), 1)} | {fmt_num(e_ta.get('npu_temperature_c'), 1)} | - |",
    ]

    lb = native.get("load_breakdown")
    if isinstance(lb, dict):
        lines.extend([
            "",
            f"> Native 加载拆解: `file_read={fmt_num(lb.get('file_read_ms'), 2)} ms`, "
            f"`rknn_init={fmt_num(lb.get('rknn_init_ms'), 2)} ms`, "
            f"`query_attr={fmt_num(lb.get('query_attr_ms'), 2)} ms`, "
            f"`set_core_mask={fmt_num(lb.get('set_core_mask_ms'), 2)} ms`",
        ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Native RKNN vs EdgeFlow benchmark JSONs.")
    parser.add_argument("--native", required=True, type=Path, help="Native RKNN benchmark JSON report")
    parser.add_argument("--edgeflow", required=True, type=Path, help="EdgeFlow bench rknn JSON report")
    args = parser.parse_args()

    native = load_json(args.native)
    ef = load_json(args.edgeflow)
    print(render_markdown(native, ef))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
