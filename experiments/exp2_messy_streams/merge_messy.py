"""Merge per-seed JSON outputs from Experiment 2 into a unified 3-seed summary + plots."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from experiments.exp2_messy_streams.plot_messy import plot_baseline_vs_fixed, plot_messy_suite
from experiments.exp2_messy_streams.run_messy_continual import summarize_scenario


METHOD_ORDER = [
    "dense",
    "std_moe_lb",
    "auction_moe",
    "auction_fullcov_emb",
    "auction_bigram_v2",
    "auction_bigram_v2_skipj",
    "joint_oracle",
]


def merge_jsons(in_paths: List[Path], out_json: Path) -> None:
    merged_scenarios: Dict[str, Dict[str, Any]] = {}
    for p in in_paths:
        data = json.loads(p.read_text())
        for sc, sc_data in data["scenarios"].items():
            if sc not in merged_scenarios:
                merged_scenarios[sc] = {
                    "separation": sc_data["separation"],
                    "domain_names": sc_data["domain_names"],
                    "by_key": {},
                }
            for r in sc_data["results"]:
                merged_scenarios[sc]["by_key"][(r["method"], int(r["seed"]))] = r

    out_data: Dict[str, Any] = {
        "sources": [str(p) for p in in_paths],
        "scenarios": {},
    }
    for sc, info in merged_scenarios.items():
        results = sorted(
            info["by_key"].values(),
            key=lambda r: (
                int(r["seed"]),
                METHOD_ORDER.index(r["method"]) if r["method"] in METHOD_ORDER else 99,
            ),
        )
        summary = summarize_scenario(results, info["domain_names"], sc)
        out_data["scenarios"][sc] = {
            "separation": info["separation"],
            "domain_names": info["domain_names"],
            "summary": summary,
            "results": results,
        }

    out_json.write_text(json.dumps(out_data, indent=2))
    plot_messy_suite(
        out_data,
        out_json.with_suffix(".png"),
        "Experiment 2: Messy Continual Streams (3 Seeds, Equal FLOPs)",
    )
    plot_baseline_vs_fixed(
        out_data,
        out_json.with_name(out_json.stem + "_routing_diff.png"),
        "Experiment 2 Routing Comparison: baseline auction_moe vs auction_bigram_v2 (Seed 0)",
    )
    print(f"\nMerged JSON: {out_json}")
    print(f"Saved plot : {out_json.with_suffix('.png')}")
    print(f"Saved diff : {out_json.with_name(out_json.stem + '_routing_diff.png')}")


if __name__ == "__main__":
    out_p = Path(sys.argv[1])
    in_ps = [Path(s) for s in sys.argv[2:]]
    merge_jsons(in_ps, out_p)
