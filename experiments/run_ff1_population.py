# Script for experiment 1 (population sweep)

import os
import json
from datetime import datetime
import random

from runner import run_instance  # <-- hier importieren wir deinen Runner


if __name__ == "__main__":

    import random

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

                # für jede Route ein zufälliges Prefix wählen
                route_ids = list(inst_routes.keys())
                rng.shuffle(route_ids)  # Shuffle Reihenfolge, um Bias zu vermeiden

                for ridx in route_ids:
                    route = inst_routes[ridx]
                    if not route:
                        inst_commit[ridx] = []
                        continue

                    remaining = n_commit_total - committed_count
                    if remaining <= 0:
                        inst_commit[ridx] = []
                        continue

                    # Obergrenze: nicht mehr als die Route-Länge oder das Restkontingent
                    max_prefix = min(len(route), remaining)

                    # Zieh eine zufällige Länge (0 .. max_prefix)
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


    # Ordner für Ergebnisse im aktuellen Verzeichnis des Skripts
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

    seed = 42
    p_as = [0.8]

    commit_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    commit_levels = [0.1]
    iterations = 2000

    all_initial_results = []
    all_initial_solution_values = []
    # First calculate best solution
    for problem in problem_files[:2]:
        result = run_instance(
            problem_file=problem,
            seed=seed,
            iterations=2000,
            p_a=0.8,
            log_exp1=False  # <-- Flag für Experiment 1
        )
        all_initial_results.append(result["summary"]["solution_routes"])
        all_initial_solution_values.append((result["summary"]["solution_cost"], result["summary"]["solution_num_vehicles"]))

    all_results = []
    commits = calculate_commits(commit_levels, all_initial_results, seed)

    for idx, problem in enumerate(problem_files):
        for commit_level, commited_routes in commits.items():
            current_commits = commited_routes[idx]
            for p_a in p_as:
                    result = run_instance(
                        problem_file=problem,
                        seed=seed,
                        iterations=2000,
                        p_a=p_a,
                        log_exp1=True,
                        commits=current_commits,
                    )
                    all_results.append(result)

    # Am Ende alles einmalig in JSON schreiben
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"[DONE] Results saved to {outpath}")
