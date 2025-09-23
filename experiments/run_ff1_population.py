# Script for experiment 1 (population sweep)

import os
import json
from datetime import datetime
import random

from runner import run_instance  # <-- hier importieren wir deinen Runner


if __name__ == "__main__":

    def calculate_commits(commit_levels, results, seed):
        """
        Berechnet committed Prefixes für verschiedene Commit-Levels,
        verteilt möglichst gleichmäßig über die Fahrzeuge.
        Verhindert, dass komplette Routen committet werden.
        """
        all_commits = {}

        for cl in commit_levels:
            rng = random.Random(seed)
            level_commits = []

            for inst_idx, inst_routes in enumerate(results):
                all_clients = [c for r in inst_routes.values() for c in r]
                n_clients = len(all_clients)
                n_commit_total = max(1, int(cl * n_clients))

                inst_commit = {}
                route_ids = list(inst_routes.keys())
                rng.shuffle(route_ids)

                num_routes = len(route_ids)
                if num_routes == 0:
                    continue

                base_quota = n_commit_total // num_routes
                remainder = n_commit_total % num_routes

                for i, ridx in enumerate(route_ids):
                    route = inst_routes[ridx]
                    if not route:
                        inst_commit[ridx] = []
                        continue

                    target = base_quota + (1 if i < remainder else 0)

                    # Max prefix length: at most len(route) - 1
                    max_prefix = max(1, len(route) - 1)
                    prefix_len = min(max_prefix, target)

                    inst_commit[ridx] = route[:prefix_len]

                # fill up to 25 routes with empty lists
                for ridx in range(len(inst_routes), 25):
                    inst_commit[ridx] = []

                level_commits.append(inst_commit)

            all_commits[cl] = level_commits

        return all_commits


    def export_result_to_json(result):
        """
        Exportiert ein PyVRP Result-Objekt in ein kompaktes JSON-Format,
        das direkt für Plotting geeignet ist.
        """
        summary = result["summary"]

        logs_combined = {}
        if isinstance(result["logs"], list):
            for d in result["logs"]:
                logs_combined.update(d)
        else:
            logs_combined = result["logs"]

        json_obj = {
            "problem": summary.get("problem"),
            "seed": summary.get("seed"),
            "parameters": {
                "p_a": summary.get("p_a"),
                "p_na": summary.get("p_na"),
                "tightness_threshold": summary.get("tightness_threshold"),
                "capacity_threshold": summary.get("capacity_threshold"),
                "iterations": summary.get("iterations"),
            },
            "final_solution": {
                "cost": summary.get("solution_cost"),
                "num_vehicles": summary.get("solution_num_vehicles"),
            },
            "logs": {
                "costs": [
                    {"iters": entry["iters"], "cost": entry["sol_cost"]}
                    for entry in logs_combined.get("iterations_results_costs", [])
                ],
                "vehicles": [
                    {"iters": entry["iters"], "num_vehicles": entry["num_vehicles"]}
                    for entry in logs_combined.get("iterations_results_vehicles", [])
                ],
                "feasible": [
                    {"iters": entry["iters"], "feasible": entry["feasible"]}
                    for entry in logs_combined.get("iterations_results_feasible", [])
                ],
            },
        }
        return json_obj

    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Zeitstempel → eindeutiger Run-Ordner
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, f"exp_ff1_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # Konfiguration
    problem_files = [
        "r105-0.0_nv25.txt",
        "r205-0.0_nv25.txt",
        "c105-0.0_nv25.txt",
        "c205-0.0_nv25.txt",
        "rc105-0.0_nv25.txt",
        "rc205-0.0_nv25.txt",
    ]

    seed = 42
    p_as = [1.0, 0.75, 0.5, 0.25, 0.0]
    commit_levels = [0.1, 0.2, 0.3, 0.5, 0.75]
    iterations = 2500

    all_initial_results = []
    initial_solutions = {}

    # First calculate best solution
    for problem in problem_files:
        result = run_instance(
            problem_file=problem,
            seed=seed,
            iterations=iterations,
            p_a=0.8,
            time_threshold=1,
            capacity_threshold=1,
            log_exp1=False,
        )
        all_initial_results.append(result["summary"]["solution_routes"])
        initial_cost = result["summary"]["solution_cost"]
        initial_veh = result["summary"]["solution_num_vehicles"]
        initial_solutions[problem] = (initial_cost, initial_veh)

    results_per_problem = {problem: [] for problem in problem_files}
    commits = calculate_commits(commit_levels, all_initial_results, seed)

    for idx, problem in enumerate(problem_files):
        for commit_level, commited_routes in commits.items():
            current_commits = commited_routes[idx]
            for p_a in p_as:
                print(
                    f"Running {problem} | seed={seed}, commit_level={commit_level}, "
                    f"p_a={p_a}, p_na={round(1 - p_a, 2)} for iterations={iterations}\n"
                )
                result = run_instance(
                    problem_file=problem,
                    seed=seed,
                    iterations=iterations,
                    p_a=p_a,
                    log_exp1=True,
                    commits=current_commits,
                )
                relevant_result = export_result_to_json(result)
                relevant_result["commit_level"] = commit_level
                relevant_result["parameters"]["p_a"] = p_a

                init_cost, init_veh = initial_solutions[problem]
                relevant_result["final_solution"]["cost"] = init_cost
                relevant_result["final_solution"]["num_vehicles"] = init_veh

                results_per_problem[problem].append(relevant_result)

    # Write one JSON file per problem into run_dir
    for problem, results in results_per_problem.items():
        problem_name = os.path.splitext(problem)[0]
        outpath_problem = os.path.join(run_dir, f"{problem_name}.json")

        # falls Unterordner nötig ist
        os.makedirs(os.path.dirname(outpath_problem), exist_ok=True)

        with open(outpath_problem, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[DONE] {len(results)} results saved to {outpath_problem}")
