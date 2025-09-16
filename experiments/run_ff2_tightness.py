# Script for experiment 2 (tightness thresholds)

import os
import json
from datetime import datetime
from itertools import product
from runner import run_instance   # universeller Runner


if __name__ == "__main__":
    # Ordner für Ergebnisse
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Zeitstempel für eindeutigen Dateinamen
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = os.path.join(results_dir, f"exp_ff2_{timestamp}.json")

    # Konfiguration
    problem_files = [
        "r103-0.1_nv25.txt",
    ]
    seeds = [42]
    iterations = [500]
    p_a = 0.8  # fixed from exp1

    # Parameter sweep
    tightness_thresholds = [20, 30, 40, 50]
    capacity_thresholds = [0.3, 0.4, 0.5, 0.6]

    all_results = []

    for problem in problem_files:
        for seed in seeds:
            for iters in iterations:
                for tight, cap in product(tightness_thresholds, capacity_thresholds):
                    try:
                        result = run_instance(
                            problem_file=problem,
                            seed=seed,
                            iterations=iters,
                            p_a=p_a,
                            tightness_threshold=tight,
                            capacity_threshold=cap,
                            log_exp2=True
                        )
                        if "error" in result["summary"]:
                            print(f"[ERROR-LOGGED] {problem} | tight={tight}, cap={cap}")
                        else:
                            print(f"[SUCCESS] {problem} | tight={tight}, cap={cap}")
                        all_results.append(result)

                    except Exception as e:
                        print(f"[FATAL] {problem} crashed with {e}")
                        all_results.append({
                            "summary": {
                                "problem": problem,
                                "seed": seed,
                                "iterations": iters,
                                "tightness_threshold": tight,
                                "capacity_threshold": cap,
                                "fatal_error": str(e),
                            },
                            "logs": [],
                        })

    # JSON einmalig schreiben
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"[DONE] Results saved to {outpath}")
