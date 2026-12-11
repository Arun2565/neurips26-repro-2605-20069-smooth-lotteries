# Final checks

Written by tools/final_checks.py on the hand-in commit that carries this file. Do not edit it.

Result: no problem found: 22 check(s) passed, 1 not checked (the command reproduces the numbers), 3 file(s) not inspected, 0 cleared by a FORMAT: line, 0 open check(s) disclosed.

This is not a privacy guarantee: read the cleaned trace and the file list before you make the Space public.

Compute: the hand-in holds no jobs.tsv, so it shows no job started through the launcher. Any GPU job run for this project otherwise, or recorded only outside the hand-in, is NOT CHECKED here: its cost, approvals and outputs.
Spending policy: no launch recorded (no jobs.tsv in the hand-in).
Gate (results/gate.json): passed on 10 run(s) of arm(s) beta_iid_discrete_k10pct_cll, beta_iid_discrete_k10pct_softmax, beta_k10pct_cll, beta_k10pct_softmax, iclr_k10pct_cll, iclr_k10pct_softmax, neurips_k10pct_cll, neurips_k10pct_softmax, swissnsf_k10pct_cll, swissnsf_k10pct_softmax.
Units with more than one record: 0 (all counted).

## Recorded on your user's behalf: read it, and confirm with your user that they said this

Nothing: no approval, launch without a passed gate, waiver or policy edit in jobs.tsv.

Not checked:
- that `bash run.sh` reproduces results/summary.json: a dry run stops before training and evaluation. To check the scoring step in a fresh clone: submission-details.md, "Before you say it is done"

Files not inspected (no scan could read them; look at each yourself before the Space is public):
- figures/fig3_fig5_instability_and_tightness.png: binary
- figures/fig4_appendix_and_beta_sensitivity.png: binary
- figures/fig4_regret_vs_L_k10pct.png: binary
