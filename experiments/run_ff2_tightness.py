# Script for experiment 2 (tightness thresholds)

import os
import json
from datetime import datetime
from itertools import product
from runner import run_instance   # universeller Runner


def export_result_to_json(result):
    summary = result["summary"]

    json_obj = {
        "problem": summary.get("problem"),
        "seed": summary.get("seed"),
        "parameters": {
            "p_a": summary.get("p_a"),
            "tightness_threshold": summary.get("tightness_threshold"),
            "capacity_threshold": summary.get("capacity_threshold"),
            "iterations": summary.get("iterations"),
        },
        "final_solution": {
            "cost": summary.get("solution_cost"),
            "num_vehicles": summary.get("solution_num_vehicles"),
        },
    }

    # Fehlerfeld durchreichen, falls vorhanden
    if "error" in summary:
        json_obj["error"] = summary["error"]

    return json_obj


if __name__ == "__main__":
    # Ordner für Ergebnisse
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Zeitstempel → eindeutiger Run-Ordner
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, f"exp_ff2_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # Konfiguration
    problem_files = [
        "r103-0.1_nv25.txt",
        "r201-0.1_nv25.txt",
        "c101-0.1_nv25.txt",
        "c201-0.1_nv25.txt",
        "rc101-0.1_nv25.txt",
        "rc202-0.1_nv25.txt",
    ]
    seed = 42
    iterations = 2000  # kannst du anpassen
    p_a = 0.8  # fixiert aus Experiment 1

    # Parameter sweep
    tightness_thresholds = [10, 20, 30, 40, 50, 60, 70, 80]
    capacity_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    results_per_problem = {problem: [] for problem in problem_files}

    for problem in problem_files:
                for tight, cap in product(tightness_thresholds, capacity_thresholds):
                    result = run_instance(
                        problem_file=problem,
                        seed=seed,
                        iterations=iterations,
                        p_a=p_a,
                        tightness_threshold=tight,
                        capacity_threshold=cap,
                        log_exp2=True,
                    )

                    relevant_result = export_result_to_json(result)
                    results_per_problem[problem].append(relevant_result)


    # Schreibe ein JSON pro Problem
    for problem, results in results_per_problem.items():
        problem_name = os.path.splitext(problem)[0]
        outpath_problem = os.path.join(run_dir, f"{problem_name}.json")
        with open(outpath_problem, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[DONE] {len(results)} results saved to {outpath_problem}")
