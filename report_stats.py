'''
Prints the extra numbers quoted in the final report that main.py does not print.

0. The Phase 3 encoding (s = 1, C = 1) on the sweep's 10 subsets, the "before tuning" numbers
1. Hyperparameters chosen by cross-validation in the sweep
2. Paired difference QSVM - RBF on the same training subsets
3. Kernel spread vs shot noise (why shots hurt the 2-qubit kernel more)
4. Circuit counts and estimated time on IBM hardware
5. Two-qubit gates after routing to linear connectivity, and the chance a circuit has no CNOT error
6. Wall-clock time of one 4-qubit, 100-sample run on this machine (QSVM vs RBF)
7. Derived numbers in Discussion 4.3-4.4 (error-free probabilities, required error rate,
    full-pool circuit count, statevector memory)

Run from the repository folder:  python report_stats.py
Sections 1-5 are deterministic; section 6 depends on the machine.
'''

import json
import time
from collections import Counter

import numpy as np
import qiskit as qk
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from QSVM import feature_map, exact_kernel, quantum_circuit, run_qsvm, seed_simulator, shots
from experiments import run_classical_svm
from preprocessing import load_split, sample_training_subset, preprocess

SIZES = (10, 20, 50, 100)
N_TEST = 114


def phase3_encoding_baseline(n_repeats=10):
    '''
    The Phase 3 encoding (s = 1, C = 1) on the same 10 subsets as the sweep (seeds 0-9), exact kernel.
    Same computation as Phase 3's repeat_test_case (now commented out in experiments.py), kept here
    so the "before tuning" numbers in the report are reproducible.
    '''
    print("\n=== 0. Phase 3 encoding (s = 1, C = 1), exact kernel, 10 subsets, test accuracy ===")
    X_pool, X_test_raw, y_pool, y_test = load_split()
    for n in (2, 4):
        acc = []
        for i in range(n_repeats):
            X_raw, y_train = sample_training_subset(X_pool, y_pool, 10, i)
            X_train, X_test, _ = preprocess(X_raw, X_test_raw, n)
            acc.append(run_qsvm(X_train, y_train, X_test, y_test, C=1.0, exact=True, verbose=False)["test_acc"])
        acc = np.array(acc)
        print(f"{n} qubits, 10 patients: {acc.mean():.1%} ± {acc.std(ddof=1):.1%} (std ddof=1), "
              f"± {acc.std():.1%} (ddof=0, as printed in Phase 3)")


def hyperparameters(sweep):
    print("\n=== 1. Hyperparameters chosen by CV (10 training subsets per case) ===")
    print(f"{'Case':<10} | {'QSVM s (count)':<34} | {'QSVM C median':>13} | {'RBF C median':>12}")
    for key, runs in sweep.items():
        s = Counter(r["s"] for r in runs)
        s_txt = ", ".join(f"{k:g}: {v}" for k, v in sorted(s.items()))
        print(f"{key:<10} | {s_txt:<34} | {np.median([r['C'] for r in runs]):>13g} | "
              f"{np.median([r['rbf_C'] for r in runs]):>12g}")


def paired_differences(sweep):
    print("\n=== 2. Paired difference QSVM - RBF (same subsets), mean ± standard error ===")
    print(f"{'Case':<10} | {'shots - RBF':>16} | {'QSVM>=RBF':>9} | {'exact - RBF':>16} | {'QSVM>=RBF':>9}")
    for key, runs in sweep.items():
        row = f"{key:<10}"
        for model in ("qsvm_shots", "qsvm_exact"):
            d = np.array([r[model] - r["rbf"] for r in runs])
            row += f" | {d.mean():>+7.1%} ± {d.std(ddof=1) / np.sqrt(len(d)):>5.1%} | {int((d >= 0).sum()):>6}/10"
        print(row)


def kernel_spread(sweep):
    '''
    For each case, using the s chosen on each subset and the exact kernel:
      spread = std of the off-diagonal training-kernel values (how different the similarities are)
      noise  = mean shot-noise std of one entry, sqrt(K(1-K)/shots)
    A small spread/noise ratio means shot noise blurs which patients are similar.
    '''
    print(f"\n=== 3. Kernel spread vs shot noise ({shots} shots), exact training kernel, mean over subsets ===")
    print(f"{'Case':<10} | {'mean K':>6} | {'spread':>6} | {'noise':>6} | {'spread/noise':>12} | {'exact - shots acc':>17}")
    X_pool, X_test_raw, y_pool, _ = load_split()
    for key, runs in sweep.items():
        n, m = (int(v) for v in key.split("q_"))
        fm = feature_map(n)
        means, spreads, noises = [], [], []
        for i, r in enumerate(runs):
            X_raw, _ = sample_training_subset(X_pool, y_pool, m, i)
            X, _, _ = preprocess(X_raw, X_test_raw, n, r["s"])
            K = exact_kernel(fm, X)[~np.eye(m, dtype=bool)]
            means.append(K.mean())
            spreads.append(K.std())
            noises.append(np.sqrt(np.clip(K * (1 - K), 0, None) / shots).mean())
        gap = np.mean([r["qsvm_exact"] - r["qsvm_shots"] for r in runs])
        print(f"{key:<10} | {np.mean(means):>6.3f} | {np.mean(spreads):>6.3f} | {np.mean(noises):>6.3f} | "
              f"{np.mean(spreads) / np.mean(noises):>12.1f} | {gap:>+17.1%}")

    # where the accuracy lost to shots comes from: grouped by the C that CV chose (all sizes pooled)
    print("\nAccuracy lost to shots (exact - shots), grouped by the QSVM's C chosen by CV, all sizes pooled:")
    print(f"{'Qubits':>6} | {'C <= 10':>18} | {'C >= 100':>18}")
    for q in ("2q", "4q"):
        runs = [r for key, rs in sweep.items() if key.startswith(q) for r in rs]
        row = f"{q[0]:>6}"
        for small in (True, False):
            g = [r["qsvm_exact"] - r["qsvm_shots"] for r in runs if (r["C"] <= 10) == small]
            row += f" | {np.mean(g):>+7.1%} ({len(g):>2} runs)"
        print(row)


def hardware_time():
    '''
    IBM Quantum usage estimate: about 2 s per sub-job + (rep_delay + circuit length) per execution,
    with execution = one shot of one circuit. rep_delay defaults to 250 us on most IBM QPUs and a
    typical circuit is 50-100 us, so IBM's quick formula uses 350 us per execution.
    '''
    per_exec = (250e-6 + 50e-6, 250e-6 + 100e-6)  # low / high estimate, seconds
    print("\n=== 4. Circuits per run and estimated IBM hardware time "
          f"({shots} shots, 300-350 us per shot, +2 s per job) ===")
    print(f"{'Training size':>13} | {'train circuits':>14} | {'test circuits':>13} | {'total':>6} | {'QPU time per run':>18}")
    total_per_subset = 0
    for m in SIZES:
        train, test = m * (m - 1) // 2, N_TEST * m
        total = train + test
        total_per_subset += total
        lo, hi = (2 + total * shots * t for t in per_exec)
        print(f"{m:>13} | {train:>14} | {test:>13} | {total:>6} | {lo / 60:>6.1f}-{hi / 60:>5.1f} min")
    sweep_circuits = total_per_subset * 10 * 2  # 10 subsets x 2 qubit counts
    lo, hi = (sweep_circuits * shots * t / 3600 for t in per_exec)
    print(f"Whole sweep: {sweep_circuits:,} circuits x {shots} shots = {sweep_circuits * shots / 1e6:.0f} M executions "
          f"-> {lo:.0f}-{hi:.0f} h of QPU time (our IBM allowance: 10 min)")

    # cross-validation for s on hardware (the sweep used the exact kernel for it)
    # 100 samples, 5 folds x 3 repeats, 5 values of s; each fold fits on 80 and validates on 20
    fit, val = 80, 20
    cv = (fit * (fit - 1) // 2 + val * fit) * 5 * 3 * 5
    print(f"CV for s on hardware at 100 samples: {cv:,} circuits per subset "
          f"({cv / 16350:.0f}x the {16350:,} circuits of the run itself)")


def routing_and_noise():
    print("\n=== 5. Two-qubit gates (level 0; level 1 all-to-all and linear chain), and chance a circuit has no CNOT error ===")
    # both transpiled at optimization level 1 (cancels adjacent CNOT pairs), unlike the level-0 table in main.py
    print(f"{'Qubits':>6} | {'level 0':>7} | {'noise study':>11} | {'all-to-all CNOTs':>16} | {'linear chain CNOTs':>18} | "
          f"{'P(no error) p=0.0027':>20} | {'p=0.01':>6} | {'p=0.03':>6}")
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ["rz", "sx", "x"])
    noise.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])
    noisy_sim = AerSimulator(noise_model=noise, seed_simulator=seed_simulator)
    for n in (2, 4, 8, 16, 30):
        x = np.linspace(0.1, 1.0, n)
        qc = quantum_circuit(feature_map(n), x, x[::-1])
        basis = ["cx", "rz", "sx", "x"]
        full = qk.transpile(qc, basis_gates=basis, optimization_level=1, seed_transpiler=seed_simulator)
        n_level0 = qk.transpile(qc, basis_gates=basis, optimization_level=0, seed_transpiler=seed_simulator).num_nonlocal_gates()
        # what the noise study actually ran: Qiskit's default transpile for the noisy AerSimulator
        # (only 2 and 4 qubits were in the noise study; the simulator's target stops below 30 qubits)
        noisy = qk.transpile(qc, noisy_sim, seed_transpiler=seed_simulator).count_ops().get("cx", 0) if n <= 4 else "-"
        line = qk.transpile(qc, basis_gates=basis, coupling_map=CouplingMap.from_line(n),
                            optimization_level=1, seed_transpiler=seed_simulator)
        n2q = n_level0  # error probability uses the level-0 count from the main table
        probs = [(1 - p) ** n2q for p in (0.0027, 0.01, 0.03)]
        print(f"{n:>6} | {n_level0:>7} | {noisy:>11} | {full.num_nonlocal_gates():>16} | {line.num_nonlocal_gates():>18} | {probs[0]:>20.3g} | "
              f"{probs[1]:>6.3g} | {probs[2]:>6.3g}")


def section4_numbers():
    '''
    The derived numbers quoted in Discussion Sections 4.3 and 4.4, using the CNOT counts from
    section 5: 2 and 46 CNOTs as run in the noise study, 48 at level 0, 82 on a linear chain,
    3,480 at 30 qubits. P(no CNOT error) = (1 - p)^N_CX.
    '''
    print("\n=== 7. Derived numbers in Discussion 4.3-4.4 ===")
    p_hw = 0.0027  # median two-qubit error on IBM Heron r2 (ibm_fez), from the cited source
    print("P(no CNOT error) = (1 - p)^N_CX")
    for label, n_cx, ps in (("2 q as run", 2, (0.01, 0.03)), ("4 q as run", 46, (0.01, 0.03)),
                            ("4 q level 0", 48, (p_hw,)), ("4 q linear chain", 82, (p_hw,)),
                            ("30 q level 0", 3480, (p_hw,))):
        txt = ", ".join(f"p={p:g}: {(1 - p) ** n_cx:.3g}" for p in ps)
        print(f"  {label:<17} ({n_cx:>4} CNOTs): {txt}")
    target = (1 - p_hw) ** 48  # the 4-qubit circuit's P(no error) at today's error rate
    p_needed = 1 - target ** (1 / 3480)
    print(f"Two-qubit error for a 30-qubit circuit to match P = {target:.2f}: {p_needed:.2g} "
          f"({p_hw / p_needed:.0f}x below {p_hw})")
    m = 455  # the full training pool
    train, test = m * (m - 1) // 2, N_TEST * m
    lo, hi = ((2 + (train + test) * shots * t) / 3600 for t in (300e-6, 350e-6))
    print(f"Full pool ({m} patients): {train:,} training + {test:,} test circuits -> {lo:.1f}-{hi:.1f} h "
          f"of QPU time at {shots} shots")
    print(f"Statevector at 30 qubits: 2^30 amplitudes x 16 bytes = {2**30 * 16 / 1e9:.1f} GB")


def timing(sweep):
    print("\n=== 6. Wall-clock time, 4 qubits, 100 training samples, subset 0 (machine-dependent) ===")
    r = sweep["4q_100"][0]
    X_pool, X_test_raw, y_pool, y_test = load_split()
    X_raw, y_train = sample_training_subset(X_pool, y_pool, 100, 0)

    X_train, X_test, _ = preprocess(X_raw, X_test_raw, 4, r["s"])
    t = time.perf_counter()
    run_qsvm(X_train, y_train, X_test, y_test, C=r["C"], scale=r["s"], verbose=False)
    t_shots = time.perf_counter() - t
    t = time.perf_counter()
    run_qsvm(X_train, y_train, X_test, y_test, C=r["C"], scale=r["s"], exact=True, verbose=False)
    t_exact = time.perf_counter() - t

    X_train, X_test, _ = preprocess(X_raw, X_test_raw, 4)
    t = time.perf_counter()
    run_classical_svm(X_train, y_train, X_test, y_test, C=r["rbf_C"], gamma=r["gamma"])
    t_rbf = time.perf_counter() - t
    print(f"QSVM, AerSimulator {shots} shots (incl. kernel checks): {t_shots:8.2f} s")
    print(f"QSVM, exact statevector kernel:                 {t_exact:8.2f} s")
    print(f"RBF SVM (fit + predict):                        {t_rbf * 1e3:8.2f} ms")


if __name__ == "__main__":
    sweep = json.load(open("results/sweep.json"))
    phase3_encoding_baseline()
    hyperparameters(sweep)
    paired_differences(sweep)
    kernel_spread(sweep)
    hardware_time()
    routing_and_noise()
    timing(sweep)
    section4_numbers()
