# Script for experiment 1 (population sweep)

import os
import json
from datetime import datetime
import random

from runner import run_instance  # <-- hier importieren wir deinen Runner


if __name__ == "__main__":

    def calculate_commits(commit_levels, results):
        """
        Berechnet committed Prefixes für verschiedene Commit-Levels.

        :param commit_levels: Liste von floats (z.B. [0.1, 0.2, 0.5])
        :param results: Liste von Dicts, die die Lösung pro Instanz enthalten.
                        Jedes Dict hat Routen (z.B. {0: [83, 45, 84], 1: [96, 99, 6], ...})
        :return: Dict mit Struktur {commit_level: [commits_pro_instanz]}
                 wobei commits_pro_instanz = {route_id: [committed_clients]} ist
        """
        all_commits = {}

        for cl in commit_levels:
            level_commits = []

            for inst_idx, inst_routes in enumerate(results):
                # Alle besuchten Clients sammeln
                all_clients = []
                for ridx, route in inst_routes.items():
                    all_clients.extend(route)

                n_clients = len(all_clients)
                n_commit = max(1, int(cl * n_clients))  # mindestens 1 commiten

                # Auswahl: entweder zufällig oder nach Reihenfolge
                committed_clients = set(random.sample(all_clients, n_commit))

                # Mapping: pro Route die committed Prefixes
                inst_commit = {}
                for ridx, route in inst_routes.items():
                    prefix = []
                    for client in route:
                        if client in committed_clients:
                            prefix.append(client)
                        else:
                            break  # nur Prefix erlauben, danach abbrechen
                    inst_commit[ridx] = prefix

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

    seeds = [42]
    p_as = [0.8]

    commit_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    iterations = 2000

    all_initial_results = []

    # First calculate best solution
    for problem in problem_files:
        result = run_instance(
            problem_file=problem,
            seed=seeds[0],
            iterations=2000,
            p_a=0.8,
            log_exp1=False  # <-- Flag für Experiment 1
        )
        all_initial_results.append(result["summary"]["solution_routes"])


    all_results = []
    commits = calculate_commits(commit_levels, all_initial_results)

    for problem in problem_files:
        for seed in seeds:
            for p_a in p_as:
                    result = run_instance(
                        problem_file=problem,
                        seed=seed,
                        iterations=2000,
                        p_a=p_a,
                        log_exp1=True,
                        commits = commits# <-- Flag für Experiment 1
                    )
                    all_results.append(result)

    # Am Ende alles einmalig in JSON schreiben
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"[DONE] Results saved to {outpath}")
