#!/usr/bin/env python3
"""Build results/summary.json, results/records.jsonl, and results/gate_records.jsonl
deterministically from results/results.json and data/upstream_reference.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"


def main() -> None:
    with open(RESULTS / "results.json") as f:
        data = json.load(f)
    with open(DATA / "upstream_reference.json") as f:
        ref = json.load(f)

    k10 = data["regret_vs_L"]["k10pct"]
    inst = data["single_review_instability"]
    tight = data["global_smoothness_tightness"]

    arms = []
    all_better_primary = True
    max_cll_diff_vs_upstream = 0.0
    max_sm_diff_vs_upstream = 0.0

    for ds in ["beta", "iclr", "neurips", "swissnsf"]:
        d = k10[ds]
        r_ref = ref["regret_k10pct"][ds]
        cll_l1 = float(d["regret_linear_per_k"][-1])
        sm_l1 = float(d["regret_softmax_per_k"][-1])
        ref_cll_l1 = float(r_ref["regret_linear_per_k"][-1])
        ref_sm_l1 = float(r_ref["regret_softmax_per_k"][-1])
        cll_diff = max(abs(a - b) for a, b in zip(d["regret_linear_per_k"], r_ref["regret_linear_per_k"]))
        sm_diff = max(abs(a - b) for a, b in zip(d["regret_softmax_per_k"], r_ref["regret_softmax_per_k"]))
        if ds != "beta":
            max_cll_diff_vs_upstream = max(max_cll_diff_vs_upstream, cll_diff)
            max_sm_diff_vs_upstream = max(max_sm_diff_vs_upstream, sm_diff)
        all_better_primary = all_better_primary and bool(d["cll_strictly_better_all_L"])

        arms.append({
            "arm": f"{ds}_k10pct_cll",
            "group": f"fig4_{ds}_k10pct",
            "mechanism": "clipped_linear",
            "regret_per_k_at_L1": round(cll_l1, 5),
            "upstream_regret_per_k_at_L1": round(ref_cll_l1, 5),
            "regret_reduction_vs_softmax": round(sm_l1 - cll_l1, 5),
            "strictly_better_all_15_L": bool(d["cll_strictly_better_all_L"]),
            "n": d["n"],
            "k": d["k"],
            "n_trials": d["n_trials"],
        })
        arms.append({
            "arm": f"{ds}_k10pct_softmax",
            "group": f"fig4_{ds}_k10pct",
            "mechanism": "top_k_softmax",
            "regret_per_k_at_L1": round(sm_l1, 5),
            "upstream_regret_per_k_at_L1": round(ref_sm_l1, 5),
            "regret_reduction_vs_softmax": 0.0,
            "strictly_better_all_15_L": False,
            "n": d["n"],
            "k": d["k"],
            "n_trials": d["n_trials"],
        })

    # Add sensitivity arm: literal discretized i.i.d. Beta(2,2)
    bd = k10["beta_iid_discrete"]
    arms.append({
        "arm": "beta_iid_discrete_k10pct_cll",
        "group": "fig4_beta_iid_discrete_k10pct",
        "mechanism": "clipped_linear",
        "regret_per_k_at_L1": round(float(bd["regret_linear_per_k"][-1]), 5),
        "regret_reduction_vs_softmax": round(float(bd["gap_at_L1"]), 5),
        "strictly_better_all_15_L": bool(bd["cll_strictly_better_all_L"]),
        "n": bd["n"],
        "k": bd["k"],
        "n_trials": bd["n_trials"],
    })
    arms.append({
        "arm": "beta_iid_discrete_k10pct_softmax",
        "group": "fig4_beta_iid_discrete_k10pct",
        "mechanism": "top_k_softmax",
        "regret_per_k_at_L1": round(float(bd["regret_softmax_per_k"][-1]), 5),
        "regret_reduction_vs_softmax": 0.0,
        "strictly_better_all_15_L": False,
        "n": bd["n"],
        "k": bd["k"],
        "n_trials": bd["n_trials"],
    })

    verdict = "verified" if (all_better_primary and k10["beta"]["gap_at_L1"] >= 0.06) else "inconclusive"

    summary = {
        "claim_id": "2605.20069/figure-4",
        "paper": data["paper"],
        "arxiv_id": "2605.20069",
        "upstream_commit": data["upstream_commit"],
        "verdict": verdict,
        "all_four_datasets_cll_strictly_lower_all_L": all_better_primary,
        "reported_L1_beta_gap": round(
            ref["regret_k10pct"]["beta"]["regret_softmax_per_k"][-1]
            - ref["regret_k10pct"]["beta"]["regret_linear_per_k"][-1],
            4,
        ),
        "measured_L1_beta_gap": round(float(k10["beta"]["gap_at_L1"]), 4),
        "measured_L1_beta_iid_discrete_gap": round(float(bd["gap_at_L1"]), 4),
        "real_datasets_max_cll_abs_diff_vs_upstream": round(max_cll_diff_vs_upstream, 10),
        "real_datasets_max_softmax_abs_diff_vs_upstream": round(max_sm_diff_vs_upstream, 5),
        "sec71_iclr_swissnsf_max_dp": round(float(inst["iclr"]["swiss_nsf"]["max_prob_change"]), 4),
        "sec71_neurips_swissnsf_max_dp": round(float(inst["neurips"]["swiss_nsf"]["max_prob_change"]), 4),
        "sec71_iclr_cll_l_emp": round(float(inst["iclr"]["clipped_linear_Lref"]["local_sensitivity"]), 4),
        "sec73_cll_max_tightness_ratio": round(float(tight["cll_max_ratio"]), 4),
        "sec73_softmax_max_tightness_ratio": round(float(tight["softmax_max_ratio"]), 4),
        "entrypoint": "bash run.sh",
        "hardware": "10-core Apple Silicon CPU (no GPU)",
        "runtime_min": round(float(data["runtime_sec"]) / 60.0, 2),
        "scores": ["regret_per_k_at_L1"],
        "arms": arms,
    }

    with open(RESULTS / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Full per-(dataset, L) records for transparency
    with open(RESULTS / "records.jsonl", "w") as f:
        for kname, ds_map in data["regret_vs_L"].items():
            for ds_name, d in ds_map.items():
                for L_val, r_lin, r_sm in zip(d["L"], d["regret_linear_per_k"], d["regret_softmax_per_k"]):
                    f.write(json.dumps({
                        "k_name": kname,
                        "dataset": ds_name,
                        "L": round(float(L_val), 6),
                        "regret_linear_per_k": round(float(r_lin), 6),
                        "regret_softmax_per_k": round(float(r_sm), 6),
                        "cll_wins": bool(r_lin < r_sm),
                    }) + "\n")

    # Gate records for tools/results_gate.py (higher score = better: use 1 - regret_per_k_at_L1)
    with open(RESULTS / "gate_records.jsonl", "w") as f:
        for row in arms:
            f.write(json.dumps({
                "arm": row["arm"],
                "group": row["group"],
                "run": 0,
                "score": round(1.0 - float(row["regret_per_k_at_L1"]), 6),
                "regret_per_k_at_L1": row["regret_per_k_at_L1"],
                "valid": 1.0,
            }) + "\n")

    print("Wrote results/summary.json, results/records.jsonl, and results/gate_records.jsonl")


if __name__ == "__main__":
    main()
