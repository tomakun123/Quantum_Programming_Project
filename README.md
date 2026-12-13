# Quantum_Programming_Project

QSVM with a ZZ-feature-map quantum kernel vs. a classical RBF SVM on scikit-learn's breast cancer dataset, trained on small amounts of data (PH-UY 2012 A course project).

## Files

- `QSVM.py`: feature map, kernel circuit, shot-based and exact (statevector) kernels, QSVM class, circuit statistics
- `preprocessing.py`: data loading, fixed stratified 80/20 split, standardize → PCA → scale to [0, s·π] (fitted on training data only)
- `tuning.py`: cross-validation on the training subset only: scale factor s and C for the QSVM, C and gamma for the RBF SVM
- `experiments.py`: RBF SVM baseline, Phase 3 test cases, Phase 4 full sweep, shots study and noise study
- `figures.py`: `make_figures()` saves every figure to `figures/` from the saved results
- `main.py`: runs everything in order and prints every reported number
- `report_stats.py`: prints the extra numbers in the Phase 4 report (paired differences, chosen hyperparameters, kernel spread vs shot noise, routed CNOT counts, hardware time estimates, the untuned Phase 3 baseline, the derived numbers in the Discussion); reads `results/`, about 5 minutes
- `results/`: saved results (`sweep.json`, `shots.json`, `noise.json`)
- `figures/`: saved figures (accuracy vs training size, kernel heatmaps, circuit, shots and noise)

## How to run (with venv)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
python report_stats.py
```

| Part | What it prints / saves | Time |
|---|---|---|
| Circuit table | qubits, depth and CNOT count for 2 and 4 qubits, plus 8, 16 and 30 features (scale-up) | ~2 s |
| Phase 3 test cases | 2 and 4 qubits, 10 training samples, C = 1, shots vs exact vs RBF, kernel checks | ~30 s |
| Full sweep | 10, 20, 50, 100 training samples × 2 and 4 qubits × 10 training subsets, hyperparameters from CV, mean ± std → `results/sweep.json` | ~1.5–2 h |
| Shots study | 2 qubits, 50 samples, 128 / 512 / 1024 / 4096 shots → `results/shots.json` | ~10 min |
| Noise study | 2 and 4 qubits, 20 samples, depolarizing CNOT error 0 / 0.01 / 0.03 → `results/noise.json` | ~10 min |
| Figures | 4 PNGs in `figures/` | ~5 s |

Running from scratch takes about 2–2.5 hours on a laptop. Each experiment saves its results as soon as it finishes and is skipped on the next run if its file exists, so with `results/` in place `python main.py` finishes in under a minute and only prints tables and redraws the figures. If the sweep is stopped partway, run `main.py` again and it continues from the last finished case.

To rerun one part, delete its file in `results/` (e.g. `results/shots.json`) and run `python main.py` again.

## Reproducibility

Every source of randomness is fixed, so a rerun prints the same numbers:

- Train/test split: `random_state = 42` (`preprocessing.seed`)
- Training subsets: seed `i` for subset `i` (0–9 in the sweep, 0–4 in the shots and noise studies); the Phase 3 test cases use seed 42
- Cross-validation folds: `random_state` = the subset's seed (same folds for the QSVM and the RBF SVM)
- Qiskit: `seed_simulator = seed_transpiler = 42` (`QSVM.seed_simulator`), also used for the noisy simulator

The noise study can differ by one test point between machines (floating-point differences in the noisy simulator); the saved `results/noise.json` holds the numbers we report.