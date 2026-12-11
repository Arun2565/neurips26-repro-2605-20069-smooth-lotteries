#!/usr/bin/env python3
"""Generate publication-grade reproduction figures from results/results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

BLUE = "#1d4ed8"
ORANGE = "#c85214"
TEAL = "#0d9488"
CRIMSON = "#b91c1c"
SLATE = "#475569"


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "results.json") as f:
        data = json.load(f)
    with open(DATA / "upstream_reference.json") as f:
        ref = json.load(f)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    # ------------------------------------------------------------------
    # Figure 1: Exact 4-panel reproduction of Paper Figure 4 (k/n = 10%)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.6), dpi=180)
    k10 = data["regret_vs_L"]["k10pct"]
    panels = [
        ("beta", "Beta(2,2) (n=200, r=5)"),
        ("iclr", "ICLR 2025 (n=3,710, r≥3)"),
        ("neurips", "NeurIPS 2024 (n=4,034, r≥3)"),
        ("swissnsf", "Swiss NSF (n=353, r≥5)"),
    ]
    for ax, (ds, title) in zip(axes, panels):
        d = k10[ds]
        r_ref = ref["regret_k10pct"][ds]
        L = np.array(d["L"])
        cll = np.array(d["regret_linear_per_k"])
        sm = np.array(d["regret_softmax_per_k"])

        ax.plot(L, sm, color=ORANGE, lw=2.3, label="Top-k Softmax (repro)")
        ax.plot(L, cll, color=BLUE, lw=2.5, label="Clipped Linear (repro)")
        if "regret_linear_per_k_sd" in d:
            ax.fill_between(L, cll - np.array(d["regret_linear_per_k_sd"]), cll + np.array(d["regret_linear_per_k_sd"]), color=BLUE, alpha=0.12)
            ax.fill_between(L, sm - np.array(d["regret_softmax_per_k_sd"]), sm + np.array(d["regret_softmax_per_k_sd"]), color=ORANGE, alpha=0.12)

        # Overlay authors' published reference points as hollow markers
        ax.scatter(r_ref["L"][::2], r_ref["regret_softmax_per_k"][::2], facecolors="none", edgecolors=ORANGE, s=26, linewidths=1.1, zorder=4, label="Authors CSV (Softmax)")
        ax.scatter(r_ref["L"][::2], r_ref["regret_linear_per_k"][::2], facecolors="none", edgecolors=BLUE, s=26, linewidths=1.1, zorder=4, label="Authors CSV (CLL)")

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Smoothness L")
        ax.annotate(f"L=1: {cll[-1]:.3f} vs {sm[-1]:.3f}", xy=(L[-1], cll[-1]), xytext=(0.42, 0.48),
                    textcoords="axes fraction", fontsize=8.5, color=SLATE,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.92))
    axes[0].set_ylabel("Normalized Regret (R / k)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Figure 4 Reproduction (k/n = 10%): Clipped Linear Lottery Beats Top-k Softmax at Every L", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(FIGURES / "fig4_regret_vs_L_k10pct.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Appendix G (k=33%, 50%) + Hierarchical vs Literal i.i.d. Beta Sensitivity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.7), dpi=180)
    # Panel A: ICLR across 10%, 33%, 50%
    for kname, ls, lbl in [("k10pct", "-", "10%"), ("k33pct", "--", "33%"), ("k50pct", ":", "50%")]:
        d = data["regret_vs_L"][kname]["iclr"]
        axes[0].plot(d["L"], d["regret_softmax_per_k"], color=ORANGE, ls=ls, lw=1.9, label=f"SM {lbl}")
        axes[0].plot(d["L"], d["regret_linear_per_k"], color=BLUE, ls=ls, lw=2.1, label=f"CLL {lbl}")
    axes[0].set_title("ICLR 2025 (k = 10%, 33%, 50%)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Smoothness L")
    axes[0].set_ylabel("Normalized Regret (R / k)")
    axes[0].legend(fontsize=8, ncol=2, frameon=False)

    # Panel B: NeurIPS across 10%, 33%, 50%
    for kname, ls, lbl in [("k10pct", "-", "10%"), ("k33pct", "--", "33%"), ("k50pct", ":", "50%")]:
        d = data["regret_vs_L"][kname]["neurips"]
        axes[1].plot(d["L"], d["regret_softmax_per_k"], color=ORANGE, ls=ls, lw=1.9, label=f"SM {lbl}")
        axes[1].plot(d["L"], d["regret_linear_per_k"], color=BLUE, ls=ls, lw=2.1, label=f"CLL {lbl}")
    axes[1].set_title("NeurIPS 2024 (k = 10%, 33%, 50%)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Smoothness L")
    axes[1].legend(fontsize=8, ncol=2, frameon=False)

    # Panel C: Nuance Check — Upstream Hierarchical Beta vs Literal Discretized i.i.d. Beta
    d_hier = k10["beta"]
    d_iid = k10["beta_iid_discrete"]
    axes[2].plot(d_hier["L"], d_hier["regret_softmax_per_k"], color=ORANGE, lw=2.1, label="SM (upstream hier.)")
    axes[2].plot(d_hier["L"], d_hier["regret_linear_per_k"], color=BLUE, lw=2.3, label="CLL (upstream hier.)")
    axes[2].plot(d_iid["L"], d_iid["regret_softmax_per_k"], color=ORANGE, ls="--", lw=1.9, label="SM (literal i.i.d. 10-lvl)")
    axes[2].plot(d_iid["L"], d_iid["regret_linear_per_k"], color=BLUE, ls="--", lw=2.1, label="CLL (literal i.i.d. 10-lvl)")
    axes[2].set_title("Beta(2,2) Protocol Sensitivity (k = 10%)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Smoothness L")
    axes[2].legend(fontsize=8, frameon=False)

    fig.suptitle("Appendix G Acceptance-Rate Sweeps & Synthetic Beta(2,2) Protocol Sensitivity", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_appendix_and_beta_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Sec. 7.1 Single-Review Cliff Jumps & Sec. 7.3 Global Tightness (Fig. 5)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0), dpi=180)

    # Left: Sec. 7.1 Max single-candidate probability jump |Delta p_i| for +1 review tick
    inst = data["single_review_instability"]
    ds_keys = ["beta", "iclr", "neurips", "swissnsf"]
    ds_labels = ["Beta(2,2)", "ICLR 2025", "NeurIPS 2024", "Swiss NSF"]
    x = np.arange(len(ds_keys))
    w_bar = 0.25
    swiss_dp = [inst[k]["swiss_nsf"]["max_prob_change"] for k in ds_keys]
    thresh_dp = [inst[k]["randomized_threshold"]["max_prob_change"] for k in ds_keys]
    cll_dp = [inst[k]["clipped_linear_Lref"]["max_prob_change"] for k in ds_keys]

    axes[0].bar(x - w_bar, swiss_dp, width=w_bar, color=CRIMSON, alpha=0.88, label="Swiss NSF (existing)")
    axes[0].bar(x, thresh_dp, width=w_bar, color=ORANGE, alpha=0.88, label="3-Tier Threshold (existing)")
    axes[0].bar(x + w_bar, cll_dp, width=w_bar, color=BLUE, alpha=0.92, label="Clipped Linear (L = 1/r_min)")
    axes[0].axhline(0.30, color=SLATE, ls="--", lw=1.2, label="Paper 0.30 instability threshold")
    for xi, v1, v3 in zip(x, swiss_dp, cll_dp):
        axes[0].text(xi - w_bar, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=8, color=CRIMSON, fontweight="bold")
        axes[0].text(xi + w_bar, v3 + 0.015, f"{v3:.3f}", ha="center", va="bottom", fontsize=8, color=BLUE, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylim(0, 1.06)
    axes[0].set_ylabel("Max Single-Paper Jump max_i |Δp_i|")
    axes[0].set_title("Sec. 7.1: Single-Review (+1 Tick) Instability (k=10%)", fontweight="bold")
    axes[0].legend(fontsize=8.2, frameon=False, loc="upper center", bbox_to_anchor=(0.47, 0.99))

    # Right: Sec. 7.3 Tightness (Fig. 5, n=1,000)
    recs = data["global_smoothness_tightness"]["records"]
    for k_val, marker in [(100, "o"), (333, "s"), (500, "^")]:
        sub = [r for r in recs if r["k"] == k_val]
        Ls = [r["L_target"] for r in sub]
        cll_emp = [r["cll_empirical_L"] for r in sub]
        sm_emp = [r["softmax_empirical_L"] for r in sub]
        axes[1].plot(Ls, cll_emp, color=BLUE, marker=marker, lw=1.8, ms=5, label=f"CLL (k={k_val})")
        axes[1].plot(Ls, sm_emp, color=ORANGE, marker=marker, ls="--", lw=1.6, ms=5, label=f"SM (k={k_val})")
    axes[1].plot([1, 5], [1, 5], color=SLATE, ls=":", lw=1.8, label="Theoretical upper bound (L)")
    axes[1].set_xlabel("Target Global Smoothness L")
    axes[1].set_ylabel("Empirical Worst-Case Smoothness L̂")
    axes[1].set_title("Sec. 7.3 (Fig. 5): Bound Tightness at n = 1,000", fontweight="bold")
    axes[1].legend(fontsize=7.8, ncol=2, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_fig5_instability_and_tightness.png", bbox_inches="tight")
    plt.close(fig)

    print("Wrote 3 figures in figures/")


if __name__ == "__main__":
    main()
