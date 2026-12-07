from QSVM import print_circuit_table, draw_smallest_circuit
from experiments import run_results, run_sweep, print_sweep_table, shots_study, noise_study # Added Phase 4 functions
from preprocessing import print_split_summary
from figures import make_figures


def main():
    '''
    Implementation section: circuit size table and Figure 1
    '''
    print_circuit_table()

    # PHASE 4: same table for 8, 16 and 30 features --> what a problem large enough to matter would take
    print("\nScale-up: kernel circuit for more features (30 = every feature in the dataset)")
    print_circuit_table((8, 16, 30))

    draw_smallest_circuit("kernel_circuit_2q.png")

    '''
    Results section: 2 and 4 qubits with 10 training samples, QSVM vs classical RBF SVM
    '''
    print_split_summary()
    run_results()

    '''
    PHASE 4 implementation
    - full sweep
        --> every training size x 2 and 4 qubits
        --> 10 training subsets each
    - saved to results/sweep.json --> later runs only use print instead of rerunning entire sweep
    '''
    results = run_sweep()
    print_sweep_table(results)

    '''
    PHASE 4: shots and noise study (about 20 minutes the first time; saved to results/shots.json and results/noise.json)
    '''
    shots_study()
    noise_study()

    '''
    PHASE 4: figures for the slides and report, saved to figures/ (seconds, reads results/)
    '''
    make_figures()


if __name__ == "__main__":
    main()