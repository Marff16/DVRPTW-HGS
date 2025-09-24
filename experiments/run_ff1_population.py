import os
import json
from datetime import datetime
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

from runner import run_instance  # <-- dein Runner


def calculate_commits(commit_levels, results, seed):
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
                max_prefix = max(1, len(route) - 1)
                prefix_len = min(max_prefix, target)

                inst_commit[ridx] = route[:prefix_len]

            for ridx in range(len(inst_routes), 25):
                inst_commit[ridx] = []

            level_commits.append(inst_commit)

        all_commits[cl] = level_commits
    return all_commits


def export_result_to_json(result):
    summary = result["summary"]

    logs_combined = {}
    if isinstance(result["logs"], list):
        for d in result["logs"]:
            logs_combined.update(d)
    else:
        logs_combined = result["logs"]

    return {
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
            "diversity": [
                {"iters": entry["iters"], "diversity": entry["diversity"]}
                for entry in logs_combined.get("iterations_results_diversity", [])
            ],
            "dist": [
                {"iters": entry["iters"], "amount_feasible": entry["amount_feasible"]}
                for entry in logs_combined.get("iterations_results_dist", [])
            ],
        },
    }


def worker(problem, commit_level, current_commits, p_a, seed, iterations, init_cost, init_veh):
    print(
        f"Running {problem} | seed={seed}, commit_level={commit_level}, "
        f"p_a={p_a}, p_na={round(1 - p_a, 2)} for iterations={iterations}"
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

    # überschreibe finale Lösung mit initialen Werten
    relevant_result["final_solution"]["cost"] = init_cost
    relevant_result["final_solution"]["num_vehicles"] = init_veh
    return problem, relevant_result


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, f"exp_ff1_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # === Gruppen definieren ===
    problem_files_R1 = ["r105-0.0_nv25.txt", "r106-0.0_nv25.txt", "r107-0.0_nv25.txt", "r108-0.0_nv25.txt"]
    problem_files_R2 = ["r205-0.0_nv25.txt", "r206-0.0_nv25.txt", "r207-0.0_nv25.txt", "r208-0.0_nv25.txt"]
    problem_files_C1 = ["c105-0.0_nv25.txt", "c106-0.0_nv25.txt", "c107-0.0_nv25.txt", "c108-0.0_nv25.txt"]
    problem_files_C2 = ["c205-0.0_nv25.txt", "c206-0.0_nv25.txt", "c207-0.0_nv25.txt", "c208-0.0_nv25.txt"]
    problem_files_RC1 = ["rc105-0.0_nv25.txt", "rc106-0.0_nv25.txt", "rc107-0.0_nv25.txt", "rc108-0.0_nv25.txt"]
    problem_files_RC2 = ["rc205-0.0_nv25.txt", "rc206-0.0_nv25.txt", "rc207-0.0_nv25.txt", "rc208-0.0_nv25.txt"]

    problem_groups = {
        "R1": problem_files_R1,
        "R2": problem_files_R2,
        "C1": problem_files_C1,
        "C2": problem_files_C2,
        "RC1": problem_files_RC1,
        "RC2": problem_files_RC2,
    }

    # flatten für die Berechnung/Commits
    all_problems = sum(problem_groups.values(), [])

    seed = 42
    p_as = [1.0, 0.75, 0.5, 0.25, 0.0]
    commit_levels = [0.1, 0.2, 0.3, 0.5, 0.75]
    iterations = 2000

    # === Initiale Lösungen berechnen ===
    all_initial_results = []
    initial_solutions = {}
    for problem in all_problems:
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

    # === Commits vorbereiten ===
    commits = calculate_commits(commit_levels, all_initial_results, seed)
    results_per_problem = {problem: [] for problem in all_problems}

    # === Parallel ausführen ===
    futures = []
    with ProcessPoolExecutor() as executor:
        for idx, problem in enumerate(all_problems):
            for commit_level, commited_routes in commits.items():
                current_commits = commited_routes[idx]
                init_cost, init_veh = initial_solutions[problem]
                for p_a in p_as:
                    futures.append(
                        executor.submit(
                            worker,
                            problem,
                            commit_level,
                            current_commits,
                            p_a,
                            seed,
                            iterations,
                            init_cost,
                            init_veh,
                        )
                    )

        for future in as_completed(futures):
            problem, relevant_result = future.result()
            results_per_problem[problem].append(relevant_result)

    # === Ergebnisse speichern pro Gruppe ===
    for group_name, problems in problem_groups.items():
        group_results = []
        for problem in problems:
            group_results.extend(results_per_problem[problem])

        outpath_group = os.path.join(run_dir, f"{group_name}.json")
        with open(outpath_group, "w", encoding="utf-8") as f:
            json.dump(group_results, f, indent=2, ensure_ascii=False)
        print(f"[DONE] {len(group_results)} results saved to {outpath_group}")
