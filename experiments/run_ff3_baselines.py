# Script for experiment 3 (final evaluation across all instances)

import os
import json
from datetime import datetime
from runner import run_instance   # universeller Runner


if __name__ == "__main__":
    # Ordner für Ergebnisse
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Zeitstempel für eindeutigen Dateinamen
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = os.path.join(results_dir, f"exp_ff3_{timestamp}.json")

    # Alle Instanzen aus "instances" rekursiv einsammeln
    instances_dir = os.path.join(base_dir, "..", "instances")
    problem_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(instances_dir)
        for f in files if f.endswith(".txt")
    ]

    # Nur Dateinamen speichern (für summary)
    problem_files = [os.path.basename(f) for f in problem_files]

    seeds = [42]

    # Final parameters aus Exp1 + Exp2
    p_a = 0.8
    iterations = [500]
    tightness_threshold = 30   # best aus exp2
    capacity_threshold = 0.4   # best aus exp2

    all_results = []

    for problem in problem_files:
        for seed in seeds:
            for iters in iterations:
                try:
                    result = run_instance(
                        problem_file=problem,
                        seed=seed,
                        iterations=iters,
                        p_a=p_a,
                        tightness_threshold=tightness_threshold,
                        capacity_threshold=capacity_threshold,
                        log_exp3=True
                    )
                    if "error" in result["summary"]:
                        print(f"[ERROR-LOGGED] {problem}")
                    else:
                        print(f"[SUCCESS] {problem}")
                    all_results.append(result)

                except Exception as e:
                    print(f"[FATAL] {problem} crashed with {e}")
                    all_results.append({
                        "summary": {
                            "problem": problem,
                            "seed": seed,
                            "iterations": iters,
                            "tightness_threshold": tightness_threshold,
                            "capacity_threshold": capacity_threshold,
                            "fatal_error": str(e),
                        },
                        "logs": [],
                    })

    # JSON einmalig schreiben
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"[DONE] Results saved to {outpath}")
