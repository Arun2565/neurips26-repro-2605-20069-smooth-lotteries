#!/usr/bin/env python3
"""End-to-end CPU reproduction runner for arXiv:2605.20069 (Smooth Partial Lotteries).

Supports DRY_RUN=1 for fast (<1s) validation printing 'DRY RUN OK'.
Full run reproduces:
  1. Primary Claim (Sec. 7.2, Fig. 4): Regret/k vs. L at k/n=10% across Beta, ICLR 2025,
     NeurIPS 2024, and Swiss NSF (15 L points, 10,000 Gumbel-top-k MC samples, 50 Beta trials),
     plus a sensitivity run on literal discretized i.i.d. Beta(2,2) reviews.
  2. Appendix G: k/n in {33%, 50%} across all 4 datasets.
  3. Sec. 7.1 (Fig. 3 / Table 1): Worst-case single-review one-tick instability of Swiss NSF
     and Randomized Threshold baselines vs. Clipped Linear Lottery across all 4 datasets.
  4. Sec. 7.3 (Fig. 5): Empirical worst-case global smoothness tightness at n=1,000.
  5. Demo batches JSON for the static interactive peer-review simulator (index.html).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import lotteries as lt  # noqa: E402


def run_dry() -> None:
    """Fast local smoke test verifying loaders, Algorithm 1, and Theorem 5.3."""
    for req in [
        ROOT / "data" / "iclr2025_accepted.csv",
        ROOT / "data" / "neurips2024_accepted.csv",
        ROOT / "data" / "swissnsf_mint_sections.csv",
        ROOT / "data" / "upstream_reference.json",
    ]:
        assert req.exists(), f"Missing data file: {req}"

    rng = np.random.default_rng(0)
    X, _ = lt.generate_beta_hierarchical(n=40, r=4, rng=rng)
    v = np.mean(X, axis=1)
    p_cll = lt.clipped_linear_lottery(v, k=10, L=1.0, D_u=0.25)
    p_sm = lt.softmax_topk_smooth(v, k=10, L=1.0, D_u=0.25, n_samples=200, rng=rng)
    assert abs(float(p_cll.sum()) - 10.0) < 1e-9
    assert abs(float(p_sm.sum()) - 10.0) < 1e-9
    assert float(p_cll.min()) >= -1e-12 and float(p_cll.max()) <= 1.0 + 1e-12
    print("DRY RUN OK")


def run_regret_curves(
    datasets_loaded: Dict[str, Tuple[np.ndarray, dict]],
    k_configs: List[Tuple[str, float]],
    n_L_points: int = 15,
    n_softmax_samples: int = 10_000,
    beta_trials: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """Reproduce Fig. 4 (k/n=10%) and Appendix G (33%, 50%) plus literal i.i.d. Beta sensitivity."""
    base_rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {}

    for k_name, frac in k_configs:
        out[k_name] = {}
        print(f"\n[Regret vs. L] {k_name} (frac={frac:.2%}, mc={n_softmax_samples})")
        for ds_name in ["beta", "beta_iid_discrete", "iclr", "neurips", "swissnsf"]:
            if ds_name in ("beta", "beta_iid_discrete"):
                n, rmin, rmed = 200, 5, 5
                k = max(1, min(int(round(frac * n)) if abs(frac - 1 / 3) < 0.01 else int(frac * n), n - 1))
                L_grid = np.linspace(0.5 * (1.0 / rmin), 1.0, n_L_points)
                lin_mat = np.zeros((beta_trials, n_L_points), dtype=np.float64)
                sm_mat = np.zeros((beta_trials, n_L_points), dtype=np.float64)
                for tr in range(beta_trials):
                    tr_rng = np.random.default_rng(int(base_rng.integers(2**31)))
                    if ds_name == "beta":
                        X, eval_v = lt.generate_beta_hierarchical(n=n, r=rmin, rng=tr_rng)
                    else:
                        X, eval_v = lt.generate_beta_iid_discretized(n=n, r=rmin, rng=tr_rng)
                    v_mean = np.mean(X, axis=1)
                    run_rng = np.random.default_rng(int(base_rng.integers(2**31)))
                    for j, L in enumerate(L_grid):
                        p_lin = lt.clipped_linear_lottery(v_mean, k, float(L), 1.0 / rmin)
                        p_sm = lt.softmax_topk_smooth(
                            v_mean, k, float(L), 1.0 / rmin, n_samples=n_softmax_samples, rng=run_rng
                        )
                        lin_mat[tr, j] = lt.compute_regret(eval_v, p_lin, k) / k
                        sm_mat[tr, j] = lt.compute_regret(eval_v, p_sm, k) / k

                lin_mean = lin_mat.mean(axis=0)
                sm_mean = sm_mat.mean(axis=0)
                lin_sd = lin_mat.std(axis=0)
                sm_sd = sm_mat.std(axis=0)
                out[k_name][ds_name] = {
                    "n": n,
                    "k": k,
                    "r_min": rmin,
                    "r_med": rmed,
                    "n_trials": beta_trials,
                    "L": L_grid.tolist(),
                    "regret_linear_per_k": lin_mean.tolist(),
                    "regret_softmax_per_k": sm_mean.tolist(),
                    "regret_linear_per_k_sd": lin_sd.tolist(),
                    "regret_softmax_per_k_sd": sm_sd.tolist(),
                    "cll_strictly_better_all_L": bool(np.all(lin_mean < sm_mean)),
                    "gap_at_L1": float(sm_mean[-1] - lin_mean[-1]),
                }
                print(
                    f"  {ds_name:18s}: n={n:4d}, k={k:4d} | L=1.0: CLL={lin_mean[-1]:.4f} (±{lin_sd[-1]:.4f}) "
                    f"vs SM={sm_mean[-1]:.4f} (±{sm_sd[-1]:.4f}) | gap={sm_mean[-1]-lin_mean[-1]:.4f} | all_better={bool(np.all(lin_mean < sm_mean))}"
                )
            else:
                X, meta = datasets_loaded[ds_name]
                n = X.shape[0]
                rmin = meta["r_min"]
                rmed = meta["r_med"]
                k = max(1, min(int(round(frac * n)) if abs(frac - 1 / 3) < 0.01 else int(frac * n), n - 1))
                v = np.nanmean(X, axis=1)
                L_grid = np.linspace(0.5 * (1.0 / rmin), 1.0, n_L_points)
                lin_arr = np.zeros(n_L_points, dtype=np.float64)
                sm_arr = np.zeros(n_L_points, dtype=np.float64)
                for j, L in enumerate(L_grid):
                    p_lin = lt.clipped_linear_lottery(v, k, float(L), 1.0 / rmin)
                    p_sm = lt.softmax_topk_smooth(
                        v, k, float(L), 1.0 / rmin, n_samples=n_softmax_samples, rng=base_rng
                    )
                    lin_arr[j] = lt.compute_regret(v, p_lin, k) / k
                    sm_arr[j] = lt.compute_regret(v, p_sm, k) / k

                out[k_name][ds_name] = {
                    "n": n,
                    "k": k,
                    "r_min": rmin,
                    "r_med": rmed,
                    "n_trials": 1,
                    "L": L_grid.tolist(),
                    "regret_linear_per_k": lin_arr.tolist(),
                    "regret_softmax_per_k": sm_arr.tolist(),
                    "cll_strictly_better_all_L": bool(np.all(lin_arr < sm_arr)),
                    "gap_at_L1": float(sm_arr[-1] - lin_arr[-1]),
                }
                print(
                    f"  {ds_name:18s}: n={n:4d}, k={k:4d} | L=1.0: CLL={lin_arr[-1]:.4f} "
                    f"vs SM={sm_arr[-1]:.4f} | gap={sm_arr[-1]-lin_arr[-1]:.4f} | all_better={bool(np.all(lin_arr < sm_arr))}"
                )
    return out


def run_single_review_instability(
    datasets_loaded: Dict[str, Tuple[np.ndarray, dict]],
    seed: int = 42,
) -> Dict[str, Any]:
    """Reproduce Section 7.1 single-review one-tick instability on all 4 datasets at k/n=10%."""
    print("\n[Sec. 7.1 Single-Review Instability at k/n=10%]")
    rng = np.random.default_rng(seed)
    X_beta, _ = lt.generate_beta_hierarchical(n=200, r=5, rng=rng)
    all_ds = {
        "beta": (X_beta, {"r_min": 5, "tick": 1.0 / 9.0}),
        **datasets_loaded,
    }

    results: Dict[str, Any] = {}
    for ds_name, (X, meta) in all_ds.items():
        n = X.shape[0]
        k = max(1, int(0.1 * n))
        rmin = int(meta["r_min"])
        tick = float(meta["tick"])
        L_ref = 1.0 / rmin
        v_base = np.nanmean(X, axis=1)

        p_swiss0 = lt.swiss_nsf_lottery(X, k)
        p_thresh0 = lt.randomized_threshold_lottery(X, k, band_frac=0.05)
        p_cll0 = lt.clipped_linear_lottery(v_base, k, L=L_ref, D_u=1.0 / rmin)

        # Search candidates near boundary plus top-impact items (for n<=400 all items; for ICLR/NeurIPS
        # scan full Swiss NSF and Randomized Threshold over a rich 240-paper window around the funding line + extremes)
        order = np.argsort(-v_base)
        if n <= 400:
            cand_indices = list(range(n))
        else:
            # All items near rank k, near upper/lower threshold edges, plus items with largest LOO spread
            lo, hi, _ = lt.leave_one_out_intervals(X)
            line = float(np.sort(v_base)[::-1][k - 1])
            near_line = np.where((lo <= line + 0.15) & (hi >= line - 0.15))[0]
            rank_win = order[max(0, k - 250) : min(n, k + 250)]
            cand_indices = sorted(set(near_line.tolist()) | set(rank_win.tolist()))

        def max_perturbation(mech_name: str, p0: np.ndarray) -> dict:
            best = {"local_sensitivity": 0.0, "l1_change": 0.0, "max_prob_change": 0.0, "delta": tick, "item": -1}
            for i in cand_indices:
                obs_cols = np.where(~np.isnan(X[i]))[0]
                # Pick first review that can move up or down (or min/max review for maximal LOO interval shift)
                row_vals = X[i, obs_cols]
                test_cols = sorted(set([int(obs_cols[0]), int(obs_cols[np.argmin(row_vals)]), int(obs_cols[np.argmax(row_vals)])]))
                for col in test_cols:
                    for direction in (-1.0, 1.0):
                        old_val = X[i, col]
                        new_val = float(np.clip(old_val + direction * tick, 0.0, 1.0))
                        delta = abs(new_val - old_val)
                        if delta < 1e-12:
                            continue
                        X_pert = X.copy()
                        X_pert[i, col] = new_val
                        if mech_name == "swiss_nsf":
                            p1 = lt.swiss_nsf_lottery(X_pert, k)
                        elif mech_name == "randomized_threshold":
                            p1 = lt.randomized_threshold_lottery(X_pert, k, band_frac=0.05)
                        else:
                            v1 = np.nanmean(X_pert, axis=1)
                            p1 = lt.clipped_linear_lottery(v1, k, L=L_ref, D_u=1.0 / rmin)
                        diff = np.abs(p1 - p0)
                        l1 = float(diff.sum())
                        linf = float(diff.max())
                        sens = l1 / delta
                        if sens > best["local_sensitivity"]:
                            best = {
                                "local_sensitivity": sens,
                                "l1_change": l1,
                                "max_prob_change": linf,
                                "delta": delta,
                                "item": int(i),
                            }
            return best

        res_ds = {
            "n": n,
            "k": k,
            "r_min": rmin,
            "L_ref": L_ref,
            "tick": tick,
            "swiss_nsf": max_perturbation("swiss_nsf", p_swiss0),
            "randomized_threshold": max_perturbation("randomized_threshold", p_thresh0),
            "clipped_linear_Lref": max_perturbation("clipped_linear", p_cll0),
        }
        results[ds_name] = res_ds
        print(
            f"  {ds_name:10s}: SwissNSF max|dp|={res_ds['swiss_nsf']['max_prob_change']:.3f} (L_emp={res_ds['swiss_nsf']['local_sensitivity']:.2f}) | "
            f"Thresh max|dp|={res_ds['randomized_threshold']['max_prob_change']:.3f} (L_emp={res_ds['randomized_threshold']['local_sensitivity']:.1f}) | "
            f"CLL(L={L_ref:.2f}) max|dp|={res_ds['clipped_linear_Lref']['max_prob_change']:.4f} (L_emp={res_ds['clipped_linear_Lref']['local_sensitivity']:.3f} <= {L_ref:.3f})"
        )
    return results


def run_global_smoothness_tightness(seed: int = 42) -> Dict[str, Any]:
    """Reproduce Section 7.3 (Fig. 5) worst-case empirical smoothness tightness at n=1,000."""
    print("\n[Sec. 7.3 Global Smoothness Tightness (n=1,000)]")
    n = 1000
    D_u = 0.2  # r = 5
    rng = np.random.default_rng(seed)
    records = []

    for k in [100, 333, 500]:
        for L in [1.0, 2.0, 3.0, 4.0, 5.0]:
            # Clipped Linear worst-case family: u_1..u_{k-1}=1, u_k=B, u_{k+1}..u_n=0
            v = np.zeros(n, dtype=np.float64)
            v[: k - 1] = 1.0
            best_cll = 0.0
            eps_c = 1e-4
            for B in [0.05, 0.25, 0.5, 0.75]:
                v[k - 1] = B
                p0 = lt.clipped_linear_lottery(v, k, L, D_u)
                v2 = v.copy()
                v2[k - 1] = B + eps_c
                p1 = lt.clipped_linear_lottery(v2, k, L, D_u)
                # ||Delta X||_{1,1} = r * eps_c = eps_c / D_u
                emp_L = float(np.abs(p1 - p0).sum()) / (eps_c / D_u)
                if emp_L > best_cll:
                    best_cll = emp_L

            # Top-k Softmax tightness on same worst-case family (CRN Gumbel search + fresh 20,000 final samples)
            tau = 2.0 * D_u / (np.e * L)
            # Optimal perturbation point occurs where u_k ~ tau * log((n-k)/e) or near B in [0.05..0.95]
            best_B, best_eps, best_dir, best_search = 0.5, 0.01, 1.0, 0.0
            n_search = 3000
            U_s = rng.uniform(1e-10, 1.0 - 1e-10, size=(n_search, n))
            G_s = -tau * np.log(-np.log(U_s))
            B_grid = sorted(set([0.05, 0.15, 0.3, 0.5, 0.75, 0.9, float(np.clip(tau * np.log(max(2, n - k)), 0.02, 0.98))]))
            for B in B_grid:
                v[k - 1] = B
                top0 = np.argpartition(v[None, :] + G_s, -k, axis=1)[:, -k:]
                p0_s = np.bincount(top0.ravel(), minlength=n) / n_search
                for eps_s in [0.005, 0.015]:
                    for d_s in (-1.0, 1.0):
                        B2 = float(np.clip(B + d_s * eps_s, 0.0, 1.0))
                        actual_e = abs(B2 - B)
                        if actual_e < 1e-6:
                            continue
                        v2 = v.copy()
                        v2[k - 1] = B2
                        top1 = np.argpartition(v2[None, :] + G_s, -k, axis=1)[:, -k:]
                        p1_s = np.bincount(top1.ravel(), minlength=n) / n_search
                        emp_s = float(np.abs(p1_s - p0_s).sum()) / (actual_e / D_u)
                        if emp_s > best_search:
                            best_search = emp_s
                            best_B, best_eps, best_dir = B, actual_e, d_s

            # Fresh unbiased re-evaluation with 20,000 CRN draws at chosen (best_B, best_eps, best_dir)
            n_final = 20_000
            c0 = np.zeros(n, dtype=np.float64)
            c1 = np.zeros(n, dtype=np.float64)
            v[k - 1] = best_B
            v2 = v.copy()
            v2[k - 1] = float(np.clip(best_B + best_dir * best_eps, 0.0, 1.0))
            actual_e = abs(v2[k - 1] - v[k - 1])
            rem = n_final
            while rem > 0:
                bs = min(2500, rem)
                Uf = rng.uniform(1e-10, 1.0 - 1e-10, size=(bs, n))
                Gf = -tau * np.log(-np.log(Uf))
                t0 = np.argpartition(v[None, :] + Gf, -k, axis=1)[:, -k:]
                t1 = np.argpartition(v2[None, :] + Gf, -k, axis=1)[:, -k:]
                c0 += np.bincount(t0.ravel(), minlength=n)
                c1 += np.bincount(t1.ravel(), minlength=n)
                rem -= bs
            emp_sm = float(np.abs(c1 / n_final - c0 / n_final).sum()) / (actual_e / D_u)

            rec = {
                "n": n,
                "k": k,
                "L_target": L,
                "cll_empirical_L": best_cll,
                "cll_ratio": best_cll / L,
                "softmax_empirical_L": emp_sm,
                "softmax_ratio": emp_sm / L,
            }
            records.append(rec)
            print(f"  k={k:3d}, L={L:.1f}: CLL ratio={rec['cll_ratio']:.4f} | Softmax ratio={rec['softmax_ratio']:.4f}")

    return {
        "n": n,
        "D_u": D_u,
        "softmax_final_samples": 20_000,
        "records": records,
        "cll_max_ratio": float(max(r["cll_ratio"] for r in records)),
        "softmax_max_ratio": float(max(r["softmax_ratio"] for r in records)),
    }


def export_demo_batches(datasets_loaded: Dict[str, Tuple[np.ndarray, dict]]) -> Dict[str, Any]:
    """Export compact 40-paper stratified real review slices for the interactive browser simulator."""
    demos: Dict[str, Any] = {}
    for name, (lo, hi) in [("neurips", (1, 10)), ("iclr", (1, 10)), ("swissnsf", (1, 6))]:
        X, _ = datasets_loaded[name]
        v = np.nanmean(X, axis=1)
        order = np.argsort(-v)
        # Take 40 evenly stratified papers spanning the exact real score distribution
        pick_idx = order[np.linspace(0, len(order) - 1, 40).astype(int)]
        rows = []
        for idx in pick_idx:
            obs = X[idx, ~np.isnan(X[idx])]
            raw_scores = [round(lo + (hi - lo) * float(x), 2) for x in obs]
            rows.append({"scores": raw_scores, "mean": round(lo + (hi - lo) * float(v[idx]), 3)})
        demos[name] = {"scale_min": lo, "scale_max": hi, "n_total": int(X.shape[0]), "papers": rows}
    return demos


def main() -> None:
    if os.environ.get("DRY_RUN") == "1":
        run_dry()
        return

    t0 = time.time()
    print("=== Smooth Partial Lotteries (arXiv:2605.20069) Full Local CPU Reproduction ===")
    datasets_loaded = {
        "iclr": lt.load_conference_dataset(str(ROOT / "data" / "iclr2025_accepted.csv"), "iclr2025"),
        "neurips": lt.load_conference_dataset(str(ROOT / "data" / "neurips2024_accepted.csv"), "neurips2024"),
        "swissnsf": lt.load_swiss_nsf_dataset(str(ROOT / "data" / "swissnsf_mint_sections.csv")),
    }
    for name, (X, meta) in datasets_loaded.items():
        print(f"Loaded {name:10s}: n={X.shape[0]} (dropped {meta['dropped']}), r_min={meta['r_min']}, r_med={meta['r_med']}")

    # 1 & 2. Primary Figure 4 (k=10%) + Appendix G (k=33%, k=50%)
    regret_res = run_regret_curves(
        datasets_loaded,
        k_configs=[("k10pct", 0.10), ("k33pct", 1.0 / 3.0), ("k50pct", 0.50)],
        n_L_points=15,
        n_softmax_samples=10_000,
        beta_trials=50,
        seed=42,
    )

    # 3. Section 7.1 Single-Review Instability
    instability_res = run_single_review_instability(datasets_loaded, seed=42)

    # 4. Section 7.3 Smoothness Tightness
    tightness_res = run_global_smoothness_tightness(seed=42)

    # 5. Export real-data demo slices for interactive explainer
    demos = export_demo_batches(datasets_loaded)

    elapsed = time.time() - t0
    full_out = {
        "paper": "Smooth Partial Lotteries for Stable Randomized Selection",
        "arxiv_id": "2605.20069",
        "upstream_commit": "1292b363a726bd978266ece822038c2b09b48a39",
        "runtime_sec": round(elapsed, 2),
        "datasets": {k: v[1] for k, v in datasets_loaded.items()},
        "regret_vs_L": regret_res,
        "single_review_instability": instability_res,
        "global_smoothness_tightness": tightness_res,
    }

    os.makedirs(ROOT / "results", exist_ok=True)
    with open(ROOT / "results" / "results.json", "w") as f:
        json.dump(full_out, f, indent=2)
    with open(ROOT / "results" / "demo_batches.json", "w") as f:
        json.dump(demos, f, indent=2)

    print(f"\nCompleted full reproduction in {elapsed:.1f}s -> results/results.json")


if __name__ == "__main__":
    main()
