# Script for experiment 1 (population sweep)

import os
import json
from datetime import datetime

from runner import run_instance  # <-- hier importieren wir deinen Runner


if __name__ == "__main__":
    # Ordner für Ergebnisse im aktuellen Verzeichnis des Skripts
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Zeitstempel für eindeutigen Dateinamen
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = os.path.join(results_dir, f"exp_ff1_{timestamp}.json")

    # Konfiguration
    problem_files = [
        "r103-0.1_nv25.txt",
    ]
    seeds = [42]
    p_as = [0.8]
    iterations = [800]

    all_results = []

    for problem in problem_files:
        for seed in seeds:
            for p_a in p_as:
                for iters in iterations:
                    result = run_instance(
                        problem_file=problem,
                        seed=seed,
                        iterations=iters,
                        p_a=p_a,
                        log_exp1=True   # <-- Flag für Experiment 1
                    )
                    all_results.append(result)

    # Am Ende alles einmalig in JSON schreiben
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"[DONE] Results saved to {outpath}")
