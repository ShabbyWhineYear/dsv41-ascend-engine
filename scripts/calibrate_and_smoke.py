#!/usr/bin/env python3
"""Smoke test & optional routing calibration helper against a running dsv41-ascend-engine server.

Usage:
  python3 scripts/calibrate_and_smoke.py --base-url http://127.0.0.1:8009
  python3 scripts/calibrate_and_smoke.py --base-url http://127.0.0.1:8009 --save-tier-plan /data/dsv41_engine/tier_plan.json
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request


PROMPTS = [
    ("chat", "Explain how Mixture-of-Experts routing reduces active FLOPs in 3 concise bullet points."),
    ("code", "Write a clean Python function `merge_intervals(intervals)` with O(n log n) complexity and edge-case tests."),
    ("math", "Find all real x satisfying x^2 - 7x + 12 = 0 and verify each root."),
    ("zh", "用三句话总结昇腾 NPU 与多 NUMA CPU 异构推理 MoE 大模型的核心优势。"),
]


def _req(url: str, body: dict | None = None, timeout: float = 300.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8009")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--save-tier-plan", default="", help="If set, POST /admin/save_tier_plan?path=... after smoke")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    health = _req(f"{base}/health")
    print(f"[HEALTH] {health}")

    for tag, prompt in PROMPTS:
        t0 = time.perf_counter()
        res = _req(
            f"{base}/v1/chat/completions",
            {
                "model": health.get("model", "DeepSeek-V4.1-Flash"),
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
            },
        )
        dt = time.perf_counter() - t0
        msg = res["choices"][0]["message"]["content"]
        perf = res.get("perf", {})
        usage = res.get("usage", {})
        print(
            f"[{tag:4s}] wall={dt:.2f}s | prompt={usage.get('prompt_tokens')} | "
            f"out={usage.get('completion_tokens')} | decode={perf.get('decode_tps')} tok/s | "
            f"accept={perf.get('dspark_avg_accept')} | preview={msg[:80].replace(chr(10), ' ')!r}"
        )

    metrics = _req(f"{base}/metrics")
    print(
        f"[METRICS] num_npus={metrics.get('num_npus')} | hbm={metrics.get('hbm_gib_per_npu')} GiB | "
        f"L1_hit={metrics.get('l1_hit_rate_pct')}% | L3_ring_hits={metrics.get('l3_cold_ring_hits')} | "
        f"engram_ready={metrics.get('engram_ready')}"
    )

    if args.save_tier_plan:
        out = _req(f"{base}/admin/save_tier_plan?path={args.save_tier_plan}", {})
        print(f"[TIER-PLAN] Saved: {out}")


if __name__ == "__main__":
    main()
