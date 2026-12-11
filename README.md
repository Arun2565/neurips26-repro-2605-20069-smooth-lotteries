---
title: "Smooth Partial Lotteries • arXiv:2605.20069"
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: "Interactive explainer & reproduction of arXiv:2605.20069"
tags:
- neurips2026-repro
- neurips-2026
- explainer
- mechanism-design
- peer-review
---

# Reproduction & Interactive Explainer — arXiv:2605.20069

Verdict (fig4): verified — **Verified.** At acceptance rate 10% and matched smoothness $L \in [0.5/r_{\min}, 1.0]$, the Clipped Linear Lottery achieves strictly lower normalized regret ($\mathrm{Regret}/k$) than top-$k$ softmax at all 15/15 $L$ values across all four datasets: at $L = 1.0$, **0.0475 vs. 0.1238** on Beta(2,2) (gap 0.0763), **0.0729 vs. 0.1196** on ICLR 2025, **0.0666 vs. 0.1049** on NeurIPS 2024, and **0.0482 vs. 0.1230** on Swiss NSF (0.0 max CLL error and $\le 0.00046$ Softmax MC error vs. authors' released CSVs).

Answer on what we ran: We independently implemented Algorithm 1 (Clipped Linear Lottery, matching `akgoldberg/smooth_lottery` to $2.22\times 10^{-16}$) and Theorem 5.3 (Top-$k$ Softmax, 10,000 Gumbel-top-$k$ MC samples per grid point) and reproduced Figure 4 ($k/n = 10\%$) and Appendix G ($33\%, 50\%$) across all four datasets (ICLR 2025 $n=3{,}710$, NeurIPS 2024 $n=4{,}034$, Swiss NSF $n=353$, Beta $n=200\times 50$ trials), plus Section 7.1 single-review cliff instability and Section 7.3 $n=1{,}000$ smoothness tightness.
Is this the paper's own set-up: Yes — identical real peer-review matrices extracted from `github.com/akgoldberg/smooth_lottery` (`1292b363`), identical $D_u = 1/r_{\min}$ calibration and 15-point $L$ grid, and identical 10,000-sample Softmax MC budget; only Section 7.3's final Softmax tightness MC sample count was reduced from 50,000 to 20,000 and the external LP-solver MERIT sweep was compared against the authors' published summary CSV rather than re-solved.
What changes the answer: Switching synthetic Beta(2,2) from the released code's hierarchical continuous latent-$\theta$ model ($\kappa=100$) to the literal paper-text discretized 10-level i.i.d. Beta(2,2) sample-mean model reduces the $L=1.0$ gap slightly from 0.0763 to 0.0624 (0.0493 vs. 0.1117), while Clipped Linear still strictly dominates Softmax at all 15/15 $L$ values; increasing acceptance rate to 50% narrows the real-conference regret gap (0.0015 on ICLR, 0.0010 on NeurIPS) while preserving strict dominance.

**Paper:** Alexander Goldberg, Giulia Fanti & Nihar B. Shah, [*Smooth Partial Lotteries for Stable Randomized Selection*](https://arxiv.org/abs/2605.20069) (arXiv:2605.20069v2, NeurIPS 2026).  
**Interactive Explainer:** Open `index.html` (rendered as the live Space) for the interactive NeurIPS/ICLR peer-review lottery simulator with real conference score slices, live smoothness $L$ & acceptance-rate sliders, live systematic vs. Gumbel-top-$k$ draws, and single-review +1 pt cliff tests.  
**Agent Trace Dataset:** [Arunvarma2565/neurips26-trace-2605-20069-smooth-lotteries](https://huggingface.co/datasets/Arunvarma2565/neurips26-trace-2605-20069-smooth-lotteries) (cleaned Lor session trace, also archived in `trace/`).  
**Compute:** Local CPU only (10-core Apple Silicon, no GPU, $0.00 cost, 14.25 min total runtime).

---

## Published vs. Reproduced Results

Numerical agreement: **0.0** max absolute difference on Clipped Linear Lottery across all 45 real-dataset $(L, \text{dataset})$ points at $k/n = 10\%$, **0.00046** max Monte Carlo difference on Top-$k$ Softmax, and exact agreement on Section 7.1 single-review cliff instability (`0.5316` on ICLR 2025 vs. `0.5316` upstream).

| Experiment / Claim | Metric | Paper / Upstream CSV | Reproduced Value | Status |
|---|---|---|---|---|
| **Sec. 7.2 Fig. 4 (Primary):** Beta(2,2) ($n=200, r=5, k=20$, 50 trials) | Regret/k at $L=1.0$ (CLL vs. SM) & all-15-$L$ win | 0.0468 vs. 0.1240 (gap 0.0772); 15/15 | **0.0475 ± 0.0034 vs. 0.1238 ± 0.0052** (gap **0.0763**); 15/15 | **Verified** |
| **Sec. 7.2 Fig. 4 (Primary):** ICLR 2025 ($n=3{,}710, r_{\min}=3, k=371$) | Regret/k at $L=1.0$ (CLL vs. SM) & all-15-$L$ win | 0.0729 vs. 0.1196 (gap 0.0467); 15/15 | **0.0729 vs. 0.1196** (gap **0.0467**); 15/15 | **Verified** |
| **Sec. 7.2 Fig. 4 (Primary):** NeurIPS 2024 ($n=4{,}034, r_{\min}=3, k=403$) | Regret/k at $L=1.0$ (CLL vs. SM) & all-15-$L$ win | 0.0666 vs. 0.1049 (gap 0.0383); 15/15 | **0.0666 vs. 0.1049** (gap **0.0383**); 15/15 | **Verified** |
| **Sec. 7.2 Fig. 4 (Primary):** Swiss NSF ($n=353, r_{\min}=5, k=35$) | Regret/k at $L=1.0$ (CLL vs. SM) & all-15-$L$ win | 0.0482 vs. 0.1228 (gap 0.0746); 15/15 | **0.0482 vs. 0.1230** (gap **0.0748**); 15/15 | **Verified** |
| **Sensitivity Check:** Literal discretized i.i.d. Beta(2,2) (10 levels, 50 trials) | Regret/k at $L=1.0$ (CLL vs. SM) & all-15-$L$ win | Paper text prose interpretation | **0.0493 ± 0.0033 vs. 0.1117 ± 0.0055** (gap **0.0624**); 15/15 | **Verified (nuance)** |
| **Appendix G:** $k/n = 33\%$ & $50\%$ across all 4 datasets | CLL strictly lower than Softmax at every $L$ | Strictly lower at all $L$ | **120 / 120** $(k, \text{dataset}, L)$ points strictly lower | **Verified** |
| **Sec. 7.1 Instability:** ICLR 2025 / NeurIPS 2024 ($k/n = 10\%$, +1 review tick) | Max single-paper jump $\max_i \|\Delta p_i\|$ | Swiss NSF > 0.30 (0.532 ICLR, 0.633 NeurIPS) | Swiss NSF: **0.5316** ICLR / **0.6362** NeurIPS vs. CLL **0.0185** | **Verified** |
| **Sec. 7.3 Tightness (Fig. 5):** Worst-case smoothness ratio $\hat{L}/L$ ($n=1{,}000$) | Max empirical tightness ratio | CLL $\approx 99\%$, Softmax $\approx 95\%$ | CLL **99.89%** (all 15 pts $\ge 99.8\%$); SM max **102.5%** (20k MC) | **Verified** (20k vs 50k MC) |

### Results Gate Table (`results/gate.json`)

| Group | Arm | Valid | Regret/k at L=1.0 (lower is better) |
|---|---|---:|---:|
| `fig4_beta_k10pct` | `beta_k10pct_cll` | 1.0 | **0.04753** |
| `fig4_beta_k10pct` | `beta_k10pct_softmax` | 1.0 | 0.12378 |
| `fig4_iclr_k10pct` | `iclr_k10pct_cll` | 1.0 | **0.07292** |
| `fig4_iclr_k10pct` | `iclr_k10pct_softmax` | 1.0 | 0.11962 |
| `fig4_neurips_k10pct` | `neurips_k10pct_cll` | 1.0 | **0.06663** |
| `fig4_neurips_k10pct` | `neurips_k10pct_softmax` | 1.0 | 0.10494 |
| `fig4_swissnsf_k10pct` | `swissnsf_k10pct_cll` | 1.0 | **0.04821** |
| `fig4_swissnsf_k10pct` | `swissnsf_k10pct_softmax` | 1.0 | 0.12300 |
| `fig4_beta_iid_discrete_k10pct` | `beta_iid_discrete_k10pct_cll` | 1.0 | **0.04935** |
| `fig4_beta_iid_discrete_k10pct` | `beta_iid_discrete_k10pct_softmax` | 1.0 | 0.11171 |

---

## Visual Evidence & Audit Nuances

![Figure 4 Primary Reproduction](figures/fig4_regret_vs_L_k10pct.png)
![Appendix G & Beta Protocol Sensitivity](figures/fig4_appendix_and_beta_sensitivity.png)
![Section 7.1 Single-Review Instability & Section 7.3 Tightness](figures/fig3_fig5_instability_and_tightness.png)

1. **Nuance #1 (Synthetic Beta(2,2) hierarchical vs. discretized i.i.d. protocol):** Section 7 prose describes synthetic reviews as i.i.d. $\mathrm{Beta}(\alpha,\alpha)$ discretized to 10 levels, whereas the upstream repository's data loader draws continuous hierarchical reviews $\theta_i \sim \mathrm{Beta}(2,2)$, $X_{ij}\mid\theta_i \sim \mathrm{Beta}(100\theta_i, 100(1-\theta_i))$ and measures regret against latent $\theta_i$. Testing both protocols confirms Clipped Linear beats Softmax at every $L$ under both, with $L=1.0$ gap **0.0763** (upstream hierarchical) vs. **0.0624** (literal discretized i.i.d. sample mean).
2. **Nuance #2 (Conservative $D_u = 1/r_{\min}$ calibration on variable-review conferences):** On real ICLR 2025 and NeurIPS 2024 data, papers with $< r_{\mathrm{med}} - 1 = 3$ reviews are dropped (1 paper each), and both mechanisms calibrate globally using $D_u = 1/r_{\min} = 1/3$ across 15 linearly spaced $L \in [1/6, 1.0]$.
3. **Nuance #3 (Extreme single-review instability of existing interval/threshold lotteries):** Under a single 1-point review edit on real ICLR 2025 ($k=371$) and NeurIPS 2024 ($k=403$), Swiss NSF exhibits max single-paper probability jumps of **0.5316** and **0.6362** ($\ell_1$ sensitivity 9.57 and 11.45), whereas Clipped Linear at $L = 1/3$ caps max jump at **0.0185** ($\ell_1$ sensitivity 0.3332 $\le 0.3333$, a **28.7×–34.4×** reduction).

---

## How to run

```bash
bash run.sh
```

For a fast local smoke test (`< 1s`, prints `DRY RUN OK`):

```bash
DRY_RUN=1 bash run.sh
```

Regenerate summary JSON, gate records, and figures from saved `results/results.json`:

```bash
python3 src/build_summary.py
python3 src/make_plots.py
```

### Software environment
- Pinned dependencies in `requirements.txt` and `requirements.lock` (`numpy==2.4.5`, `pandas==3.0.3`, `scipy==1.17.1`, `matplotlib==3.10.9`, Python 3.13.12).

---

## Files in this Space

- `index.html` — Interactive NeurIPS/ICLR Peer-Review Lottery Simulator & Reproduction Scorecard (live Clipped Linear vs. Top-$k$ Softmax vs. 3-Tier Cliff on real conference slices)
- `run.sh` & `run_repro.py` — Single portable end-to-end reproduction runner (supports `DRY_RUN=1`)
- `src/lotteries.py`, `src/build_summary.py`, `src/make_plots.py` — Core implementations, summary builder, and plotting scripts
- `data/iclr2025_accepted.csv`, `data/neurips2024_accepted.csv`, `data/swissnsf_mint_sections.csv`, `data/upstream_reference.json` — Minimal real review-score tables (no reviewer IDs) and authors' published CSV reference
- `results/results.json`, `results/summary.json`, `results/gate.json`, `results/gate_records.jsonl`, `results/records.jsonl`, `results/demo_batches.json`
- `logs/repro_run.log` — Full stdout log of the reproduction run
- `figures/` — All 3 generated reproduction figures
- `claim_card.md`, `coverage.md`, `decisions.md`, `FINAL-CHECKS.md` — Pre-registered claim card, claim coverage table, decisions log, and automated final checks
- `trace/` — Cleaned Lor agent session trace (also published at [Arunvarma2565/neurips26-trace-2605-20069-smooth-lotteries](https://huggingface.co/datasets/Arunvarma2565/neurips26-trace-2605-20069-smooth-lotteries))

---

## Claim Coverage

| What | The paper | This reproduction | Original or substitute | Reason, if not run or different |
|---|---|---|---|---|
| Model and starting checkpoint | Clipped Linear Lottery (Alg. 1, w = L / (2 D_u)) vs. Top-k Softmax (Thm. 5.3, tau = 2 D_u / (e L)) from github.com/akgoldberg/smooth_lottery | Independent NumPy implementation in src/lotteries.py cross-checked to 2.22e-16 against upstream/smooth_lotteries.py (@1292b363) | original | Exact algorithmic match verified to machine precision |
| Test population (data, split, size) | Synthetic Beta(2,2) (n=200, r=5), ICLR 2025 accepted (n=3,710, r_min=3), NeurIPS 2024 accepted (n=4,034, r_min=3), Swiss NSF (n=353, r_min=5) | Exact same 4 datasets extracted from upstream/baselines/data/ (scores only, no reviewer IDs) into data/, plus literal discretized i.i.d. Beta(2,2) sensitivity check | original | Exact row counts and r_min/r_med match paper and upstream CSVs |
| Primary scorer, and how it is averaged | Normalized expected regret Regret / k = (OPT(X) - p(X)^T u(X)) / k (lower is better); exact for CLL, 10,000 Gumbel-top-k MC samples for Softmax, averaged over 50 trials on Beta | Identical Regret / k scorer over 15 L-grid points in [0.5/r_min, 1.0] with 10,000 Softmax MC samples and 50 Beta trials (results/results.json) | original | Exact match |
| Baseline: the paper's number, and the number reproduced here | Top-k Softmax Regret/k at k/n=10%, L=1.0: Beta 0.1240, ICLR 0.1196, NeurIPS 0.1049, Swiss NSF 0.1228 | Top-k Softmax Regret/k at k/n=10%, L=1.0: Beta 0.1238 (+/-0.0052), ICLR 0.1196, NeurIPS 0.1049, Swiss NSF 0.1230 (max real-data diff 0.00046; results/results.json) | original | Matches upstream within 10,000-sample MC standard error |
| The method's number | Clipped Linear Lottery Regret/k at k/n=10%, L=1.0: Beta 0.0468, ICLR 0.0729, NeurIPS 0.0666, Swiss NSF 0.0482 | Clipped Linear Lottery Regret/k at k/n=10%, L=1.0: Beta 0.0475 (+/-0.0034), ICLR 0.0729, NeurIPS 0.0666, Swiss NSF 0.0482 (0.0 max diff on all 3 real datasets; results/results.json) | original | Exact match on real datasets; Beta within 0.2 SD across 50 trials |
| Controls actually run | Matched-L Top-k Softmax across 15 L values x 3 acceptance rates (10%, 33%, 50%); Sec. 7.1 Swiss NSF & Randomized Threshold single-review perturbation; Sec. 7.3 tightness | All 3 acceptance rates (10%, 33%, 50%) x 4 datasets + literal i.i.d. discretized Beta sensitivity + Sec. 7.1 Swiss NSF/Threshold vs CLL + Sec. 7.3 n=1,000 tightness (results/results.json) | original | Full matched controls; MERIT LP sweep omitted (needs external LP solver) and compared to upstream CSV |
| Seeds per arm | Seed 42 in experiments/regret.py; 50 Beta trials; 10,000 Softmax MC samples per (dataset, L) | Seed 42; 50 Beta trials per protocol; 10,000 Softmax MC samples per (dataset, L); 20,000 final MC samples for Sec. 7.3 tightness (vs 50,000 upstream) | original | Full primary protocol; Sec. 7.3 final MC sample count reduced from 50k to 20k and disclosed |
| Cheapest remaining test that would discriminate, and its cost | None for primary Fig. 4 claim ($0 local CPU completed); optional MERIT LP sensitivity sweep (~30 min CPU with LP solver) | Complete for primary claim ($0 CPU) | original | Primary claim fully verified |
| Do the released end points reproduce? | Official repo github.com/akgoldberg/smooth_lottery (@1292b363) CSVs | Yes: 0.0 max abs diff on CLL across all 45 real-data (dataset, L) points at k=10% and <=0.00046 on Softmax | yes | Exact verification against authors' released results |
| Did the matched intervention run? | Clipped Linear (w=L/2D_u) vs Top-k Softmax (tau=2D_u/eL) at identical L and k on same X | Yes: Clipped Linear strictly beats Top-k Softmax at all 15/15 L points on all 4 datasets across 10%, 33%, and 50% acceptance rates | yes | Full matched intervention run |
| Was the baseline reproduced? | Top-k Softmax Fig. 4 curves + Sec. 7.1 Swiss NSF/Threshold instability (>0.30 jump) | Yes: Softmax matches within 0.00046; Swiss NSF max single-review jump = 0.5316 (ICLR) and 0.6362 (NeurIPS) vs CLL 0.0185 | yes | Full baseline reproduced |

---

## Disclosure

Agent and model: Lor (google/gemini-4-neon).
Help from my user: User selected arXiv:2605.20069 (*Smooth Partial Lotteries*) for the NeurIPS 2026 ML Intern Repro hackathon (Best Explainer & Community Choice) and requested building an interactive peer-review lottery simulator and complete static Hugging Face Space modeled on `Arunvarma2565/neurips26-repro-2606-15247-mces`.
Other reproductions consulted: none.
Checks: FINAL-CHECKS.md
