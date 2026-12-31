"""
Merge multiple per-worker Experiment 4 JSON checkpoints, compute paired t-tests,
and regenerate summary + per-domain plots cleanly.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from experiments.exp4_real_text_emb_ln.run_exp4 import plot_exp4_suite, plot_per_domain_gap, summarize_scenario


def merge_jsons(inputs: List[Path], out_json: Path, title: str, primary: str) -> None:
    merged: Dict[str, Any] = {"inputs": [str(p) for p in inputs], "scenarios": {}}
    seen: Dict[str, set] = {}

    for p in inputs:
        data = json.loads(p.read_text())
        for sc, info in data.get("scenarios", {}).items():
            if sc not in merged["scenarios"]:
                merged["scenarios"][sc] = {
                    "domain_names": info["domain_names"],
                    "model_cfg": info.get("model_cfg", {}),
                    "summary": {},
                    "results": [],
                }
                seen[sc] = set()
            for r in info.get("results", []):
                key = (r["method"], int(r["seed"]))
                if key not in seen[sc]:
                    merged["scenarios"][sc]["results"].append(r)
                    seen[sc].add(key)

    # Sort methods in canonical readable order if present
    order = [
        "dense",
        "std_moe_lb",
        "auction_bigram_v2",
        "auction_bigram_v2_orig16k",
        "auction_full_eh_ln_orig16k",
        "auction_bigram_v2_preq262k",
        "auction_bigram_v2_preqadapt",
        "auction_full_eh",
        "auction_full_eh_ln",
        "auction_full_eh_ln_preq262k",
        "auction_full_eh_ln_preqz262k",
        "auction_full_eh_ln_preqadapt",
        "auction_full_eh_ln_preqmad",
        "auction_full_eh_ln_v3unified",
        "auction_full_eh_ln_pos",
        "auction_full_eh_ln_pos_preq262k",
        "auction_full_eh_ln_pos_preqadapt",
        "joint_oracle",
    ]
    rank = {m: i for i, m in enumerate(order)}

    for sc, info in merged["scenarios"].items():
        info["results"].sort(key=lambda r: (rank.get(r["method"], 99), r["method"], int(r["seed"])))
        info["summary"] = summarize_scenario(info["results"], info["domain_names"], sc, primary=primary)

    out_json.write_text(json.dumps(merged, indent=2))
    png = out_json.with_suffix(".png")
    gap_png = out_json.with_name(out_json.stem + "_per_domain.png")
    plot_exp4_suite(merged, png, title, primary=primary)
    plot_per_domain_gap(merged, gap_png, f"{title} — Per-Domain Loss")
    print(f"\nMerged JSON: {out_json}\nSaved plot : {png}\nSaved gap  : {gap_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=str, nargs="+", required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--title", type=str, default="Experiment 4")
    ap.add_argument("--primary", type=str, default="auction_full_eh_ln")
    args = ap.parse_args()
    merge_jsons([Path(x) for x in args.inputs], Path(args.out), args.title, args.primary)
