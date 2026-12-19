# MOTMER-VANET packet-level simulator (Python)

Reproduces Tables 2-9 and Figures 3-6 of the manuscript. Requires Python 3, NumPy, SciPy, Matplotlib (no deep-learning framework).

1. `python train_pred.py bilstm <seed> 100` / `lstm <seed> 100` (seeds 1-5) – train the mobility predictors (repeat to resume).
2. `python eval_pred.py` – Table 6, loss curves, selects `bilstm_final.npz`.
3. `python grid.py` – trust-parameter grid search (validation seeds 900-901).
4. `python run_exp.py sweep` (validation seeds 901-910), then `TAU=0.5 python run_exp.py main | scal | abl` – experiments (each call is resumable; results appended to `res_*.jsonl`).
5. `python aggregate.py` – means, SDs, confidence intervals, paired tests -> `summary.json`, `sig.json`; `python figs.py` – figures.

Seeds define mobility traces, flows and attackers; every protocol sees the same scenario for a given seed.
