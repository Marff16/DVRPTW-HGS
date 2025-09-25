import os
import json
from datetime import datetime
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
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
            "accumulated_delays": summary.get("accumulated_delays"),
        },
    }

    if "error" in summary:
        json_obj["error"] = summary["error"]

    return json_obj


def run_single(idx, problem, seed, iterations, p_a, time, cap):
    try:
        print(f"[START] {problem} | seed={seed}, iters={iterations}, "
              f"p_a={p_a}, time_threshold={time}, capacity_threshold={cap}")
        result = run_instance(
            problem_file=problem,
            seed=seed,
            iterations=iterations,
            p_a=p_a,
            time_threshold=time,
            capacity_threshold=cap,
            log_exp2=True,
        )
        return idx, problem, export_result_to_json(result)
    except Exception as e:
        print(f"[ERROR] {problem} failed: {e}")
        return idx, problem, {
            "problem": problem,
            "seed": seed,
            "parameters": {
                "p_a": p_a,
                "tightness_threshold": time,
                "capacity_threshold": cap,
                "iterations": iterations,
            },
            "error": str(e),
        }


if __name__ == "__main__":
    # Ergebnisordner
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Zeitstempel
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, f"exp_ff2_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # Problemdateien nach Dynamizitätslevel gruppiert
    problem_files_by_dyn = {
        "0.1": [
            "r105-0.1_nv25.txt",
            "r205-0.1_nv25.txt",
            "c105-0.1_nv25.txt",
            "c205-0.1_nv25.txt",
            "rc105-0.1_nv25.txt",
            "rc205-0.1_nv25.txt",
        ],
        "0.5": [
            "r105-0.5_nv25.txt",
            "r205-0.5_nv25.txt",
            "c105-0.5_nv25.txt",
            "c205-0.5_nv25.txt",
            "rc105-0.5_nv25.txt",
            "rc205-0.5_nv25.txt",
        ],
        "1.0": [
            "r105-1.0_nv25.txt",
            "r205-1.0_nv25.txt",
            "c105-1.0_nv25.txt",
            "c205-1.0_nv25.txt",
            "rc105-1.0_nv25.txt",
            "rc205-1.0_nv25.txt",
        ],
    }

    # === Auswahl: Welches Dynamizitätslevel laufen lassen? ===
    chosen_dyn = "0.1"   # <- ändere hier auf "0.5" oder "1.0"
    all_problem_files = problem_files_by_dyn[chosen_dyn]

    # Fixe Parameter
    seed = 42
    iterations = 2000
    p_a = 0.5

    # Parameter sweep
    time_thresholds = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]   # 1.0 weggelassen
    capacity_thresholds = [0.0]

    results_per_problem = {problem: [] for problem in all_problem_files}

    # Tasks vorbereiten
    tasks = []
    idx = 0
    for problem in all_problem_files:
        for time, cap in product(time_thresholds, capacity_thresholds):
            tasks.append((idx, problem, seed, iterations, p_a, time, cap))
            idx += 1

    # Parallel ausführen
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(run_single, *t) for t in tasks]
        for future in as_completed(futures):
            idx, problem, relevant_result = future.result()
            results_per_problem[problem].append((idx, relevant_result))

    # Ergebnisse pro Problem speichern
    for problem, results in results_per_problem.items():
        results.sort(key=lambda x: x[0])
        ordered_results = [r for _, r in results]

        problem_name = os.path.splitext(problem)[0]
        outpath_problem = os.path.join(run_dir, f"{problem_name}.json")
        with open(outpath_problem, "w", encoding="utf-8") as f:
            json.dump(ordered_results, f, indent=2, ensure_ascii=False)
        print(f"[DONE] {len(ordered_results)} results saved to {outpath_problem}")
