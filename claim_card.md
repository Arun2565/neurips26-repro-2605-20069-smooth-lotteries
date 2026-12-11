# Claim Card — arXiv:2605.20069 (Section 7.2, Figure 4 & Paper-Wide Verification)

## Primary Claim (Organizer Assigned)

- **Claim, in one sentence:** At acceptance rate 10% and matched smoothness $L$, the Clipped Linear Lottery has strictly lower normalized regret ($\mathrm{Regret}/k$) than top-$k$ softmax at every $L \in [0.5/r_{\min}, 1.0]$ on all four datasets: synthetic Beta(2,2), ICLR 2025, NeurIPS 2024, and Swiss NSF (e.g., at $L = 1.0$: about 0.05 vs. 0.12 on Beta and Swiss NSF, 0.07 vs. 0.12 on ICLR, and 0.07 vs. 0.105 on NeurIPS).
- **Where it is in the paper (table or figure, page):** Section 7.2, Figure 4 (page 16); extended to $k/n \in \{33\%, 50\%\}$ in Appendix G, to existing partial lottery instability in Section 7.1 (Figure 3), and to global smoothness tightness in Section 7.3 (Figure 5).
- **The metric, its unit, and how it is aggregated:**
  1. Normalized expected regret $\mathrm{Regret}(\mathcal{D}; X)/k = \frac{1}{k}\big(\mathrm{OPT}(X) - p(X)^\top u(X)\big)$ on normalized $[0, 1]$ review utilities (lower is better). Exact for Clipped Linear Lottery; estimated via $10{,}000$ Gumbel-top-$k$ Monte Carlo samples for top-$k$ softmax. Averaged across 50 synthetic draws on Beta; single fixed real dataset on ICLR 2025, NeurIPS 2024, and Swiss NSF.
  2. Additional checks: empirical local sensitivity $\|\Delta p\|_1 / \|\Delta X\|_{1,1}$ and max single-candidate probability jump $\max_i |\Delta p_i|$ under single-review one-tick perturbations (Section 7.1), and worst-case empirical smoothness ratio $\hat{L}/L$ at $n = 1{,}000$ (Section 7.3).
- **The method's row and number (Clipped Linear Lottery, $w = L / (2 D_u)$):**
  - Published Figure 4 / upstream CSVs at $k/n = 10\%, L = 1.0$: Beta $0.0468$, ICLR 2025 $0.0729$, NeurIPS 2024 $0.0666$, Swiss NSF $0.0482$.
- **The baseline rows it is compared with, and their numbers:**
  - Top-$k$ Softmax (Gumbel-top-$k$, $\tau = 2 D_u / (e L)$) at $k/n = 10\%, L = 1.0$: Beta $0.1240$, ICLR 2025 $0.1196$, NeurIPS 2024 $0.1049$, Swiss NSF $0.1228$.
  - Existing partial lottery baselines (Section 7.1): Swiss NSF interval lottery and Randomized Threshold ($\max |\Delta p_i| > 0.30$ on ICLR 2025 and NeurIPS 2024 under a single one-point review change).
- **Every dataset or environment the claim names:**
  1. Synthetic Beta reviews ($n = 200, r = 5$): tested under BOTH the released code's hierarchical Beta(2,2) $\kappa=100$ latent-$\theta$ protocol (50 trials) AND the literal paper description (i.i.d. Beta(2,2) discretized to 10 levels, regret on sample mean, 50 trials).
  2. Real ICLR 2025 accepted papers ($n = 3{,}710$ after dropping papers with $< r_{\mathrm{med}} - 1 = 3$ reviews; scores 1–10; $r_{\min} = 3$).
  3. Real NeurIPS 2024 accepted papers ($n = 4{,}034$ after dropping papers with $< 3$ reviews; scores 1–10; $r_{\min} = 3$).
  4. Real Swiss NSF grant proposals ($n = 353$, `mint_sections.csv`; scores 1–6; $r_{\min} = 5$).
- **Seeds and spread in the paper:** Fixed seed `42` in `experiments/regret.py`; 50 trials with standard deviation on synthetic Beta; $10{,}000$ Gumbel-top-$k$ Monte Carlo samples per $(L, \text{dataset})$ point.
- **Released code and data (link, commit), and how our audit compares:**
  - Official author repository: `https://github.com/akgoldberg/smooth_lottery` at commit `1292b363a726bd978266ece822038c2b09b48a39`.
  - Contains all three real peer-review datasets (extracted without reviewer IDs or text metadata into `data/` for self-contained execution).
  - Pre-run code audit noted two subtle nuances between paper prose and released code: (1) synthetic Beta in `data_utils.py` uses a continuous hierarchical model (`theta ~ Beta(2,2)`, `X|theta ~ Beta(100*theta, 100*(1-theta))`) and computes regret against latent `theta` rather than discretized i.i.d. `Beta(2,2)` sample means; (2) on variable-$r$ real datasets, `mechanisms.py` calibrates both rules using $D_u = 1/r_{\min}$ and sweeps 15 linearly spaced $L \in [0.5/r_{\min}, 1.0]$. Both the exact upstream protocol and the literal discretized i.i.d. Beta interpretation will be run and reported explicitly.
- **What I will run, and what I will not run (with the reason):**
  - Run (local CPU, $0):
    1. Independent from-scratch verification of Algorithm 1 (Clipped Linear Lottery) and Theorem 5.3 (Top-$k$ Softmax) against `upstream/smooth_lotteries.py`.
    2. Primary Claim (Figure 4, $k/n = 10\%$): Full 15-point $L$-grid across all 4 datasets with $10{,}000$ Softmax MC samples (50 trials on Beta), plus a matched sensitivity run on literal discretized i.i.d. Beta(2,2).
    3. Appendix G ($k/n \in \{33\%, 50\%\}$): Full 15-point $L$-grid across all 4 datasets ($10{,}000$ Softmax MC samples).
    4. Section 7.3 Tightness (Figure 5): Worst-case empirical smoothness ratio $\hat{L}/L$ at $n = 1{,}000, k \in \{100, 333, 500\}, L \in \{1, 2, 3, 4, 5\}$ for Clipped Linear (exact) and Top-$k$ Softmax ($20{,}000$ final MC samples; upstream used $50{,}000$, disclosed explicitly).
    5. Section 7.1 Existing Lottery Instability: Exact single-review one-tick worst-case sensitivity for Swiss NSF and Randomized Threshold vs. Clipped Linear on all 4 datasets at $k/n = 10\%$.
  - Will not run: Full MERIT LP sensitivity sweep across all 4,034 NeurIPS papers (requires external commercial/LP stack `cvxpy`/`gurobi` per `baselines/README.md` and ~30 min of LP solves; we run exact Swiss NSF + Randomized Threshold directly and compare against the published MERIT values in `data/upstream_reference.json`, disclosed explicitly).
- **What would count for the claim, and what against it (Falsification Criterion):**
  - For: At $k/n = 10\%$ and matched $L \in [0.5/r_{\min}, 1.0]$, Clipped Linear Lottery achieves strictly lower $\mathrm{Regret}/k$ than Top-$k$ Softmax at every tested $L$ across all four datasets, with $L = 1.0$ values matching the paper's Figure 4 curves and a Beta(2,2) gap around $\approx 0.07$ under both hierarchical and literal i.i.d. Beta protocols.
  - Against: Softmax achieves $\mathrm{Regret}/k \le$ Clipped Linear at any $L$ on any dataset, or the Beta(2,2) gap at $L = 1.0$ is much smaller than $\approx 0.07$.
- **Written on 2026-12-11, before running any reproduction experiments.**
