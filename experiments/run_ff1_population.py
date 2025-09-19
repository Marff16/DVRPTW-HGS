# Script for experiment 1 (population sweep)

import os
import json
from datetime import datetime
import random

from runner import run_instance  # <-- hier importieren wir deinen Runner


if __name__ == "__main__":

    import random

    import random

    import math
    import random


    def calculate_commits(commit_levels, results, seed):
        """
        Berechnet committed Prefixes für verschiedene Commit-Levels.

        :param commit_levels: Liste von floats (z.B. [0.1, 0.2, 0.5])
        :param results: Liste von Dicts, die die Lösung pro Instanz enthalten.
                        Jedes Dict hat Routen (z.B. {0: [83, 45, 84], 1: [96, 99, 6], ...})
        :param seed: Random-Seed für Reproduzierbarkeit
        :return: Dict mit Struktur {commit_level: [commits_pro_instanz]}
                 wobei commits_pro_instanz = {route_id: [committed_clients]} ist
                 und IMMER 25 Einträge enthält.
        """
        rng = random.Random(seed)
        all_commits = {}

        for cl in commit_levels:
            level_commits = []

            for inst_idx, inst_routes in enumerate(results):
                # Alle besuchten Clients zählen
                all_clients = [c for r in inst_routes.values() for c in r]
                n_clients = len(all_clients)

                # wie viele insgesamt committet werden sollen
                n_commit_total = max(1, int(cl * n_clients))

                inst_commit = {}
                committed_count = 0

                # zufällige Reihenfolge, um Bias zu vermeiden
                route_ids = list(inst_routes.keys())
                rng.shuffle(route_ids)

                for ridx in route_ids:
                    route = inst_routes[ridx]
                    if not route:
                        inst_commit[ridx] = []
                        continue

                    remaining = n_commit_total - committed_count
                    if remaining <= 0:
                        inst_commit[ridx] = []
                        continue

                    # Obergrenze: Hälfte der Route (aufgerundet), aber nicht mehr als verbleibend
                    max_prefix = min(math.ceil(len(route) / 1.5), remaining)

                    # mindestens 0, höchstens max_prefix
                    prefix_len = rng.randint(0, max_prefix)
                    prefix = route[:prefix_len]

                    inst_commit[ridx] = prefix
                    committed_count += len(prefix)

                # Auffüllen bis genau 25 Routen existieren
                for ridx in range(len(inst_routes), 25):
                    inst_commit[ridx] = []

                level_commits.append(inst_commit)

            all_commits[cl] = level_commits

        return all_commits


    import json


    def export_result_to_json(result):
        """
        Exportiert ein PyVRP Result-Objekt in ein kompaktes JSON-Format,
        das direkt für Plotting geeignet ist.
        """
        summary = result["summary"]

        # logs ist eine Liste von Dicts -> zu einem Dict zusammenführen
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

    # Zeitstempel für eindeutigen Dateinamen
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = os.path.join(results_dir, f"exp_ff1_{timestamp}.json")

    # Konfiguration
    problem_files = [
        "r103-0.0_nv25.txt",
        "r201-0.0_nv25.txt",
        "c101-0.0_nv25.txt",
        "c201-0.0_nv25.txt",
        "rc101-0.0_nv25.txt",
        "rc202-0.0_nv25.txt",
    ]

    problem_files = [
        "r103-0.0_nv25.txt"
    ]

    seed = 42
    p_as = [1.0, 0.75, 0.5, 0.25, 0.0]

    commit_levels = [0.1, 0.2, 0.3, 0.5, 0.75]
    iterations = 2500

    all_initial_results = []
    all_initial_solution_values = []

    # First calculate best solution
    # store initial solutions by problem name
    initial_solutions = {}
    for problem in problem_files:
        result = run_instance(
            problem_file=problem,
            seed=seed,
            iterations=iterations,
            p_a=0.8,
            log_exp1=False  # <-- Flag für Experiment 1
        )
        all_initial_results.append(result["summary"]["solution_routes"])
        initial_cost = result["summary"]["solution_cost"]
        initial_veh = result["summary"]["solution_num_vehicles"]
        initial_solutions[problem] = (initial_cost, initial_veh)

    all_results = []
    commits = calculate_commits(commit_levels, all_initial_results, seed)

    for idx, problem in enumerate(problem_files):
        for commit_level, commited_routes in commits.items():
            current_commits = commited_routes[idx]
            for p_a in p_as:
                    result = run_instance(
                        problem_file=problem,
                        seed=seed,
                        iterations=iterations,
                        p_a=p_a,
                        log_exp1=True,
                        commits=current_commits,
                    )
                    relevant_result = export_result_to_json(result)
                    # Zusatz: commit_level und p_a für Plot identifizieren
                    relevant_result["commit_level"] = commit_level
                    relevant_result["parameters"]["p_a"] = p_a

                    # overwrite with initial values (important!)
                    init_cost, init_veh = initial_solutions[problem]
                    relevant_result["final_solution"]["cost"] = init_cost
                    relevant_result["final_solution"]["num_vehicles"] = init_veh

                    all_results.append(relevant_result)

    #  Alles in eine Datei dumpen
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"[DONE] {len(all_results)} results saved to {outpath}")
