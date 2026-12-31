"""
Diagnostic plot for Part B (real public text V=2048):
  Panel 1: H=16381 (in-sample baseline) excess NLL matrix — hash-collision collapse!
  Panel 2: H=262141 (prequential out-of-sample baseline) excess NLL matrix — crisp diagonal!
  Panel 3: OODCoherenceBuffer LOO bigram MI (mean + p10..p90) comparing H=16381 vs H=262141
           (exposing junk MI hallucination under H=16381 and clean separation under H=262141).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core.paths import results_dir
from experiments.exp4_real_text_emb_ln.exp4_variants import PrequentialBigramTracker


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Experiment 4 Part B real-text diagnostic plot.")
    ap.add_argument("--out-dir", type=str, default=str(results_dir("exp4_real_text_emb_ln")))
    args = ap.parse_args()
    base = Path(args.out_dir)
    diag = json.loads((base / "real_text_diag.json").read_text())
    bundle = torch.load(base / "real_data_cache/dataset_real_v2048_T64_tr6000_te512_j20_s42.pt", map_location="cpu")
    names = list(bundle["domain_names"])
    V = int(bundle["vocab_size"])
    tr_tok, tr_dom = bundle["train_tokens"], bundle["train_domains"].numpy()
    te_tok, au_tok, au_dom = bundle["test_tokens"], bundle["audit_tokens"], bundle["audit_domains"].numpy()
    idx = [np.where(tr_dom == d)[0] for d in range(5)]

    mat_16k = np.asarray(diag["bigram"]["H16381"]["excess_mat"], dtype=np.float64)

    # Recompute prequential H=262141 excess NLL matrix cleanly
    trks = []
    for d in range(4):
        tr = PrequentialBigramTracker(V, n_buckets=262141, distance_mode="excess")
        sd = tr_tok[idx[d], :-1]
        for p in range(0, 3000, 32):
            tr.update(sd[p : p + 32])
        trks.append(tr)
    mat_262k = np.zeros((4, 5), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            mat_262k[i, j] = float(trks[i].distance(te_tok[j, :, :-1]).mean().item())
        mat_262k[i, 4] = float(trks[i].distance(au_tok[au_dom == 4, :-1]).mean().item())

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9))

    for ax, mat, ttl in [
        (axes[0], mat_16k, "H=16381 + In-Sample mu\n(67% coll: collapsed!)"),
        (axes[1], mat_262k, "H=262141 + Prequential mu\n(7% coll: 3-5 nat separation)"),
    ]:
        im = ax.imshow(mat, cmap="RdYlBu_r", vmin=-0.5, vmax=6.0, aspect="auto")
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_yticks(range(4))
        ax.set_yticklabels(names[:4], fontsize=9)
        ax.set_xlabel("Evaluated Domain")
        ax.set_ylabel("Tracker Domain")
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        for i in range(4):
            for j in range(5):
                v = mat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color=("white" if (v > 4.2 or v < -0.2) else "black"), fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Excess NLL (nats)")

    # Panel 3: OODCoherenceBuffer LOO-MI (cap=192) H=16381 vs H=262141
    ax = axes[2]
    cats = names[:4] + ["junk", "mix50_prose_junk"]
    disp = ["prose", "python", "gsm8k", "sql", "junk", "50/50\nprose+junk"]
    x = np.arange(len(cats))
    w = 0.36
    for offset, key, lbl, col in [
        (-w / 2, "cap192_H16381", "H=16381 (coll=87%)", "#d9534f"),
        (w / 2, "cap192_H262141", "H=262141 (coll=19%)", "#0275d8"),
    ]:
        d_mi = diag["loo_mi"][key]
        meds = np.array([d_mi[c]["median"] for c in cats])
        p10 = np.array([d_mi[c]["p10"] for c in cats])
        p90 = np.array([d_mi[c]["p90"] for c in cats])
        ax.errorbar(
            x + offset, meds, yerr=[meds - p10, p90 - meds],
            fmt="o", capsize=4, markersize=7, lw=2, color=col, label=lbl,
        )
    ax.axhline(0.80, color="#d9534f", ls="--", lw=1.2, alpha=0.8, label="Old min_mi=0.80")
    ax.axhline(0.25, color="#0275d8", ls=":", lw=1.4, alpha=0.9, label="New min_mi=0.25")
    ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(disp, fontsize=9)
    ax.set_ylabel("LOO Bigram MI (nats, med & p10-p90)")
    ax.set_title("OODCoherenceBuffer (cap=192)\nReal Text vs Shuffled Junk", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("Part B Diagnostic: Why Naive HashedBigram (H=16381) Fails on Real Text (V=2048)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    out_png = base / "partB_real_text_diag.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved diagnostic plot: {out_png}")


if __name__ == "__main__":
    main()
