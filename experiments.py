import numpy as np
from sklearn.svm import SVC
from typing import Literal

from QSVM import run_qsvm, shots
from preprocessing import load_split, sample_training_subset, preprocess, seed

# Phase 4 implementation: cross-validation tuning of the RBF SVM and the QSVM
import json
import os
from tuning import tune_qsvm, tune_rbf

# PHASE 4: noise study swaps QSVM.simulator
import QSVM
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

'''
 Purpose of this file:
    1. Classical baseline: SVM with an RBF kernel (same C as the QSVM)
    2. Run the QSVM and the classical SVM on identical, identically preprocessed data
    3. Print the results tables and the comparison with the Phase 2 prediction
'''

C = 1.0  # same regularization for both models so only the kernel differs


def run_classical_svm(X_train, y_train, X_test, y_test, C=C, gamma: float | Literal["scale", "auto"] = "scale"):
    '''
    # PHASE 4 CHANGE: new `gamma` argument so the CV-tuned gamma can be passed in
    Classical reference: scikit-learn SVC with the RBF kernel (gamma="scale", the default)
    '''
    model = SVC(kernel="rbf", C=C, gamma=gamma).fit(X_train, y_train)
    train_acc = float(model.score(X_train, y_train))
    test_acc = float(model.score(X_test, y_test))
    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "generalization_gap": train_acc - test_acc,
    }


def run_test_case(n_features, n_train, seed=seed, shots=shots):
    '''
    One test case: one training subset, one feature count, three models on the same split
        - QSVM with the shot-based kernel (AerSimulator, `shots` per kernel entry)
        - QSVM with the exact statevector kernel (noiseless reference for the shot-based kernel)
        - classical RBF SVM (reference answer)
    '''
    X_pool, X_test_raw, y_pool, y_test = load_split()
    X_train_raw, y_train = sample_training_subset(X_pool, y_pool, n_train, seed)
    X_train, X_test, prep = preprocess(X_train_raw, X_test_raw, n_features)

    qsvm = run_qsvm(X_train, y_train, X_test, y_test, C=C, shots=shots, verbose=False)
    qsvm_exact = run_qsvm(X_train, y_train, X_test, y_test, C=C, exact=True, verbose=False)
    rbf = run_classical_svm(X_train, y_train, X_test, y_test)

    # always predicting the larger training class --> the accuracy any useful model must beat
    majority_class = np.bincount(y_train).argmax()

    return {
        "n_features": n_features,
        "n_train": n_train,
        "n_test": len(y_test),
        "shots": shots,
        "train_circuits": n_train * (n_train - 1) // 2,  # upper triangle of K_train
        "test_circuits": len(y_test) * n_train,          # every test point vs every training point
        "train_classes": np.bincount(y_train).tolist(),   # [malignant, benign]
        "pca_variance": float(prep.named_steps["pca"].explained_variance_ratio_.sum()),
        "majority_acc": float(np.mean(y_test == majority_class)),
        "qsvm": qsvm,
        "qsvm_exact": qsvm_exact,
        "rbf": rbf,
    }


def print_test_case(case):
    '''Results table for one test case.'''
    n, m = case["n_features"], case["n_train"]
    print(f"\n=== Test case: {n} PCA features / {n} qubits, {m} training samples ===")
    print("Ran on: local Qiskit AerSimulator (noiseless), seed_simulator = seed_transpiler = 42")
    print(f"Shots: {case['shots']} per kernel entry; "
          f"{case['train_circuits']} training + {case['test_circuits']} test kernel circuits")
    malignant, benign = case["train_classes"]
    print(f"Training subset: {malignant} malignant / {benign} benign; "
          f"test set: {case['n_test']} patients (fixed 20% split)")
    print(f"PCA keeps {case['pca_variance']:.1%} of the training variance")
    print()
    print(f"{'Model':<26} | {'Kernel':<22} | {'Train acc':>9} | {'Test acc':>8} | {'Gap':>6}")
    print("-" * 82)
    rows = [
        ("QSVM", f"quantum, {case['shots']} shots", case["qsvm"]),
        ("QSVM (exact reference)", "quantum, statevector", case["qsvm_exact"]),
        ("Classical SVM (reference)", "RBF, C=1", case["rbf"]),
    ]
    for name, kernel, r in rows:
        print(f"{name:<26} | {kernel:<22} | {r['train_acc']:>9.1%} | {r['test_acc']:>8.1%} | "
              f"{r['generalization_gap']:>+6.1%}")
    print(f"{'Majority-class baseline':<26} | {'-':<22} | {'-':>9} | {case['majority_acc']:>8.1%} | {'-':>6}")

    q = case["qsvm"]
    print()
    print("Kernel checks (shot-based training kernel):")
    print(f"  min K(x, x) over training points: {q['min_self_kernel']:.4f}   (ideal: 1)")
    print(f"  K_train symmetric:                {q['is_symmetric']}")
    print(f"  max |K_shots - K_exact|:          {q['max_kernel_error_vs_exact']:.4f}   "
          f"(1 std of shot noise <= 1/(2*sqrt({case['shots']})) = {0.5 / np.sqrt(case['shots']):.4f})")
    print(f"  mean off-diagonal K:              {q['mean_off_diagonal_K']:.4f}")


def print_prediction_check(cases):
    '''Compare each test case with the Phase 2 prediction: QSVM test accuracy >= RBF SVM test accuracy.'''
    print("\n=== Phase 2 prediction: QSVM performs at least as well as the classical RBF SVM ===")
    print(f"{'Test case':<22} | {'QSVM test':>9} | {'RBF test':>8} | {'QSVM - RBF':>10} | Prediction holds?")
    print("-" * 74)
    for case in cases:
        q, r = case["qsvm"]["test_acc"], case["rbf"]["test_acc"]
        label = f"{case['n_features']} qubits, {case['n_train']} train"
        print(f"{label:<22} | {q:>9.1%} | {r:>8.1%} | {q - r:>+10.1%} | {'yes' if q >= r else 'no'}")

#####
# Phase 3 implementation (exact kernel, C=1, 10 samples only), being replaced with full sweep for Phase 4 below
#####

# def repeat_test_case(n_features, n_train, n_repeats=10):
#     '''
#     Is one 10-sample draw representative? Repeat the test case on n_repeats different
#     training subsets (seeds 0..n_repeats-1), same fixed test set.
#     Uses the exact statevector kernel: it matched the shot-based kernel above and runs in seconds.
#     '''
#     X_pool, X_test_raw, y_pool, y_test = load_split()
#     qsvm_acc, rbf_acc = [], []
#     for s in range(n_repeats):
#         X_train_raw, y_train = sample_training_subset(X_pool, y_pool, n_train, s)
#         X_train, X_test, _ = preprocess(X_train_raw, X_test_raw, n_features)
#         qsvm_acc.append(run_qsvm(X_train, y_train, X_test, y_test, C=C, exact=True, verbose=False)["test_acc"])
#         rbf_acc.append(run_classical_svm(X_train, y_train, X_test, y_test)["test_acc"])
#     return np.array(qsvm_acc), np.array(rbf_acc)


# def print_repeat_check(test_cases, n_repeats=10):
#     print(f"\n=== Robustness check: {n_repeats} random training subsets per test case "
#           f"(exact kernel, same test set) ===")
#     print(f"{'Test case':<22} | {'QSVM test (mean ± std)':>22} | {'RBF test (mean ± std)':>21}")
#     print("-" * 71)
#     for n, m in test_cases:
#         q, r = repeat_test_case(n, m, n_repeats)
#         label = f"{n} qubits, {m} train"
#         print(f"{label:<22} | {q.mean():>14.1%} ± {q.std():>5.1%} | {r.mean():>13.1%} ± {r.std():>5.1%}")

def run_results(test_cases=((2, 10), (4, 10))):
    '''Results section: run every (n_features, n_train) test case and print all tables.'''
    cases = [run_test_case(n, m) for n, m in test_cases]
    for case in cases:
        print_test_case(case)
    print_prediction_check(cases)
    # print_repeat_check(test_cases) // Phase 3 check, now replaced with the full sweep below
    return cases

### PHASE 4: full sweep ###

def repeat_test_case(n_features, n_train, n_repeats=10):
    '''
    One test case repeated on n_repeats training subsets (seeds 0..n_repeats-1), same test set.
    For each subset: tune on the training subset (CV), then test the QSVM with shots,
    the QSVM with the exact kernel, and the RBF SVM.
    '''
    X_pool, X_test_raw, y_pool, y_test = load_split()
    runs = []

    for i in range(n_repeats):
        X_train_raw, y_train = sample_training_subset(X_pool, y_pool, n_train, i)

        # hyperparameters from cross-validation on the training subset only
        q = tune_qsvm(X_train_raw, y_train, n_features, i)
        r = tune_rbf(X_train_raw, y_train, n_features, i)

        # QSVM: features scaled to [0, s*pi] with the chosen s
        X_train, X_test, _ = preprocess(X_train_raw, X_test_raw, n_features, q["scale"])
        qsvm_shots = run_qsvm(X_train, y_train, X_test, y_test, C=q["C"], scale=q["scale"], verbose=False)
        qsvm_exact = run_qsvm(X_train, y_train, X_test, y_test, C=q["C"], scale=q["scale"], exact=True, verbose=False)

        # RBF SVM: features in [0, pi]
        X_train, X_test, _ = preprocess(X_train_raw, X_test_raw, n_features)
        rbf = run_classical_svm(X_train, y_train, X_test, y_test, C=r["C"], gamma=r["gamma"])

        runs.append({
            "s": q["scale"], "C": q["C"],             # chosen QSVM settings
            "rbf_C": r["C"], "gamma": r["gamma"],     # chosen RBF settings
            "qsvm_shots": qsvm_shots["test_acc"],
            "qsvm_exact": qsvm_exact["test_acc"],
            "rbf": rbf["test_acc"],
        })
    return runs


def run_sweep(sizes=(10, 20, 50, 100), qubits=(2, 4), n_repeats=10, path="results/sweep.json"):
    '''
    Runs every (qubits, training size) case and saves the file after each one.
    Cases already in the file are skipped, so a stopped run continues where it left off.
    '''
    results = json.load(open(path)) if os.path.exists(path) else {}

    for n in qubits:
        for m in sizes:
            key = f"{n}q_{m}"
            if key in results:
                continue
            print(f"Running {n} qubits, {m} training samples ...", flush=True)
            results[key] = repeat_test_case(n, m, n_repeats)

            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(results, f, indent=2)
    return results


def print_sweep_table(results):
    '''Test accuracy, mean ± std over the training subsets, for every case.'''
    print("\n=== Full sweep: test accuracy, mean ± std over training subsets ===")
    print(f"{'Case':<20} | {'QSVM shots':>15} | {'QSVM exact':>15} | {'RBF SVM':>15}")
    print("-" * 74)
    for key, runs in results.items():
        n, m = key.split("q_")
        label = f"{n} qubits, {m} train"
        row = f"{label:<20}"
        for model in ("qsvm_shots", "qsvm_exact", "rbf"):
            acc = np.array([run[model] for run in runs])
            row += f" | {acc.mean():>7.1%} ± {acc.std(ddof=1):>5.1%}"
        print(row)

### PHASE 4: shots and noise study ###

def shots_study(n_features=2, n_train=50, shot_counts=(128, 512, 1024, 4096), n_repeats=5, path="results/shots.json"):
    '''
    Same case rerun at several shot counts (s and C tuned once per training subset, exact kernel).
    Results are saved to `path`; if the file already exists it is only printed.
    '''
    if os.path.exists(path):
        runs = json.load(open(path))
    else:
        X_pool, X_test_raw, y_pool, y_test = load_split()
        runs = []
        for i in range(n_repeats):
            X_train_raw, y_train = sample_training_subset(X_pool, y_pool, n_train, i)
            q = tune_qsvm(X_train_raw, y_train, n_features, i)
            X_train, X_test, _ = preprocess(X_train_raw, X_test_raw, n_features, q["scale"])

            run = {"exact": run_qsvm(X_train, y_train, X_test, y_test, C=q["C"], scale=q["scale"], exact=True, verbose=False)["test_acc"]}
            for n_shots in shot_counts:
                run[str(n_shots)] = run_qsvm(X_train, y_train, X_test, y_test, C=q["C"], scale=q["scale"], shots=n_shots, verbose=False)["test_acc"]
            runs.append(run)

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(runs, f, indent=2)

    print(f"\n=== Shots study: {n_features} qubits, {n_train} training samples, test accuracy mean ± std ===")
    for key in runs[0]:
        acc = np.array([run[key] for run in runs])
        label = "exact kernel" if key == "exact" else f"{key} shots"
        print(f"{label:<14} | {acc.mean():>6.1%} ± {acc.std(ddof=1):>5.1%}")


def noise_study(qubits=(2, 4), n_train=20, noise_levels=(0.0, 0.01, 0.03), n_repeats=5, path="results/noise.json"):
    '''
    Small case on a noisy simulator: depolarizing error p on every CNOT and p/10 on every 1-qubit gate.
    QSVM.py runs every circuit on its module-level `simulator`, so we swap that for each noise level
    and put the noiseless one back at the end. Saved to `path`; if the file exists it is only printed.
    '''
    if os.path.exists(path):
        results = json.load(open(path))
    else:
        noiseless = QSVM.simulator
        X_pool, X_test_raw, y_pool, y_test = load_split()
        results = {}
        for n in qubits:
            results[f"{n}q"] = []
            for i in range(n_repeats):
                X_train_raw, y_train = sample_training_subset(X_pool, y_pool, n_train, i)
                q = tune_qsvm(X_train_raw, y_train, n, i)
                X_train, X_test, _ = preprocess(X_train_raw, X_test_raw, n, q["scale"])

                run = {}
                for p in noise_levels:
                    noise = NoiseModel()
                    if p > 0:
                        noise.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["rz", "sx", "x"])
                        noise.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx"])
                    QSVM.simulator = AerSimulator(noise_model=noise, seed_simulator=QSVM.seed_simulator)
                    r = run_qsvm(X_train, y_train, X_test, y_test, C=q["C"], scale=q["scale"], verbose=False)
                    run[str(p)] = {"test_acc": r["test_acc"], "kernel_error": r["max_kernel_error_vs_exact"]}
                results[f"{n}q"].append(run)
        QSVM.simulator = noiseless

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\n=== Noise study: {n_train} training samples, 1024 shots, CNOT error p (1-qubit gates p/10) ===")
    print(f"{'Case':<6} | {'p':>5} | {'Test acc':>15} | {'max |K - K_exact|':>17}")
    for case, runs in results.items():
        for p in runs[0]:
            acc = np.array([run[p]["test_acc"] for run in runs])
            err = np.mean([run[p]["kernel_error"] for run in runs])
            print(f"{case:<6} | {p:>5} | {acc.mean():>7.1%} ± {acc.std(ddof=1):>5.1%} | {err:>17.3f}")