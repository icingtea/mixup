#!/usr/bin/env python3
"""Aggregate a benchmark results directory into a Markdown report.

Reads ``runs.jsonl`` (scenario summary), ``ledger/*.jsonl`` (per-expert / per-layer
timings from the node's MetricsCollector), and ``metrics/*/residency.jsonl`` (where each
expert lived over time), and prints a single Markdown document.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def pct(n: float, d: float) -> str:
    return f"{100 * n / d:.1f}%" if d else "-"


def summarize(results_dir: Path, model: str) -> str:
    lines: list[str] = []
    w = lines.append
    runs = load_jsonl(results_dir / "runs.jsonl")

    w(f"# Benchmark: {model}")
    w("")
    if not runs:
        w("_(no runs found)_")
        return "\n".join(lines)

    w(f"Runs: {len(runs)} | Results dir: `{results_dir}`")
    w("")

    # ---- 1. Throughput by generation scenario -------------------------------
    w("## Generation throughput")
    w("")
    w("| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for scenario in sorted({r["scenario"] for r in runs if r["scenario"].startswith("generation")}):
        rows = [r for r in runs if r["scenario"] == scenario]
        tps = [r.get("tokens_per_second", 0) for r in rows]
        dense = [r.get("dense_seconds", 0) or 0 for r in rows]
        disp = [r.get("dispatch_seconds", 0) or 0 for r in rows]
        w(
            f"| {scenario} | {len(rows)} | {rows[0].get('tokens', '?')} | "
            f"{statistics.mean(tps):.2f} | {statistics.median(tps):.2f} | "
            f"{min(tps):.2f} | {max(tps):.2f} | "
            f"{statistics.mean(dense):.1f} | {statistics.mean(disp):.1f} |"
        )
    w("")

    # ---- 2. Fault-injection timings -----------------------------------------
    w("## Fault-injection timings (seconds)")
    w("")
    fault: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        s = r["scenario"]
        if "failover_seconds" in r:
            fault["leader-failover"].append(r["failover_seconds"])
        if "expert_death_seconds" in r:
            fault[s].append(r["expert_death_seconds"])
        if "rejoin_seconds" in r:
            fault[s].append(r["rejoin_seconds"])
        if "solo_seconds" in r:
            fault[s].append(r["solo_seconds"])
    if fault:
        w("| scenario | metric | n | mean | median | p95 | min | max |")
        w("|---|---|---|---|---|---|---|---|")
        for s in sorted(fault):
            vals = sorted(fault[s])
            n = len(vals)
            p95 = vals[int(n * 0.95) - 1] if n else 0.0
            w(
                f"| {s} | seconds | {n} | {statistics.mean(vals):.3f} | "
                f"{statistics.median(vals):.3f} | {p95:.3f} | "
                f"{min(vals):.3f} | {max(vals):.3f} |"
            )
        w("")

    # ---- 2b. In-flight request outcome during failover ----------------------
    inflight = [r for r in runs if "in_flight_completed" in r]
    if inflight:
        w("## In-flight request during failover")
        w("")
        completed = sum(1 for r in inflight if r.get("in_flight_completed"))
        errored = len(inflight) - completed
        w(f"failover runs with in-flight request: {len(inflight)} | "
          f"completed: {completed} | errored: {errored}")
        w("")

    # ---- 3. Expert + layer ledger ------------------------------------------
    ledger: list[dict] = []
    for p in sorted((results_dir / "ledger").rglob("*.jsonl")) if (results_dir / "ledger").exists() else []:
        ledger.extend(load_jsonl(p))

    experts = [e for e in ledger if e.get("type") == "expert"]
    layers = [l for l in ledger if l.get("type") == "layer"]
    gens = [g for g in ledger if g.get("type") == "generation"]

    if experts:
        w("## Expert round-trip timings (per expert HTTP request)")
        w("")
        w(f"expert records: {len(experts)} | layer records: {len(layers)} | generation records: {len(gens)}")
        w("")

        def ms(v: list[float]) -> str:
            return f"{1000 * statistics.mean(v):.2f} ms" if v else "-"

        server = [e["server_seconds"] for e in experts if "server_seconds" in e]
        network = [e["network_seconds"] for e in experts if "network_seconds" in e]
        serialize = [e["serialize_seconds"] for e in experts if "serialize_seconds" in e]
        deserialize = [e["deserialize_seconds"] for e in experts if "deserialize_seconds" in e]
        http = [e["http_seconds"] for e in experts if "http_seconds" in e]
        w("| field | mean |")
        w("|---|---|")
        w(f"| server_seconds (expert GPU/CPU compute) | {ms(server)} |")
        w(f"| network_seconds (RTT) | {ms(network)} |")
        w(f"| serialize_seconds | {ms(serialize)} |")
        w(f"| deserialize_seconds | {ms(deserialize)} |")
        w(f"| http_seconds (total round-trip) | {ms(http)} |")
        w("")

        # per-serving-node expert compute (the ``expert`` field is the node that ran it)
        by_node: dict[str, list[float]] = defaultdict(list)
        for e in experts:
            if "expert" in e and "server_seconds" in e:
                by_node[e["expert"]].append(e["server_seconds"])
        if by_node:
            w("### Expert compute by serving node")
            w("")
            w("| node | n | mean server_seconds | mean network_seconds |")
            w("|---|---|---|---|")
            for node in sorted(by_node):
                ns = [
                    e["network_seconds"]
                    for e in experts
                    if e.get("expert") == node and "network_seconds" in e
                ]
                w(
                    f"| {node} | {len(by_node[node])} | {ms(by_node[node])} | "
                    f"{ms(ns) if ns else '-'} |"
                )
            w("")

        # which experts were used (activation frequency)
        expert_use: Counter = Counter()
        for e in experts:
            if "expert" in e:
                # 'expert' is the node name that served it; also count the layer slot
                expert_use[e.get("expert", "?")] += 1
        if expert_use:
            w("### Experts used (served-expert count)")
            w("")
            w("| node | count |")
            w("|---|---|")
            for node, n in expert_use.most_common():
                w(f"| {node} | {n} |")
            w("")

    # ---- 4. Expert residency over time -------------------------------------
    resid_files = sorted((results_dir / "metrics").rglob("residency.jsonl")) if (results_dir / "metrics").exists() else []
    if resid_files:
        w("## Expert residency (where experts lived over time)")
        w("")
        w(f"residency sample files: {len(resid_files)}")
        w("")
        # Each line: {"t": <epoch>, "<node>": {"/store" response: owned, resident, ...}}
        # Aggregate: per node, min/max/mean resident count + owned count.
        node_resident: dict[str, list[int]] = defaultdict(list)
        node_owned: dict[str, list[int]] = defaultdict(list)
        for f in resid_files:
            for line in load_jsonl(f):
                for node, snap in line.items():
                    if node == "t" or not isinstance(snap, dict):
                        continue
                    if "resident" in snap and isinstance(snap["resident"], int):
                        node_resident[node].append(snap["resident"])
                    owned = snap.get("owned")
                    if isinstance(owned, list):
                        node_owned[node].append(len(owned))
        if node_resident:
            w("| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |")
            w("|---|---|---|---|---|---|---|")
            for node in sorted(node_resident):
                r = node_resident[node]
                o = node_owned.get(node, [])
                owned_mean = statistics.mean(o) if o else 0
                max_possible = owned_mean * 32  # 32 layers per owned expert
                w(
                    f"| {node} | {len(r)} | {owned_mean:.1f} | {statistics.mean(r):.0f} | "
                    f"{min(r)} | {max(r)} | {pct(statistics.mean(r), max_possible)} |"
                )
            w("")

    # ---- 5. Raw scenario list ----------------------------------------------
    w("## Scenario run log")
    w("")
    w("| scenario | run | tokens | tok/s | leader | key metric |")
    w("|---|---|---|---|---|---|")
    for r in runs:
        key = (
            r.get("failover_seconds", r.get("expert_death_seconds", r.get("rejoin_seconds", r.get("solo_seconds", ""))))
        )
        w(
            f"| {r['scenario']} | {r.get('run', '?')} | {r.get('tokens', '-')} | "
            f"{r.get('tokens_per_second', '-')} | {r.get('leader', '-')} | {key} |"
        )
    w("")

    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: summarize_bench.py <results_dir> [--model NAME]", file=sys.stderr)
        return 2
    results_dir = Path(sys.argv[1])
    model = "mixup"
    if "--model" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1]
    print(summarize(results_dir, model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
