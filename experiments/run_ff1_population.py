# Script for experiment 1

import os
import json
import time
from datetime import datetime

from src.problem.parser import parse_vrptw_txt
from src.generator.requestRevealer import StochasticRequestRevealer
from src.dvrptw_env import DVRPTW_Env
from src.algorithm.HGS import HGS


def run_instance(problem_file, seed, p_a, iterations):
    problem = parse_vrptw_txt(problem_file, is_experiment=True)

    # RequestRevealer auf statisch (δ=0.0)
    revealer = StochasticRequestRevealer(problem.requests, dynamicity_level=0.0, seed=seed)
    problem.requests = revealer.get_new_requests()

    # Policy initialisieren mit Logging
    hgs = HGS(
        problem,
        seed=seed,
        p_a=p_a,
        stopping_criterion=0,
        iterations=iterations,
        log_exp1=True,
    )

    # Environment initialisieren
    env = DVRPTW_Env(problem, render=False)

    # Simulation starten
    current_time = 0
    start = time.perf_counter()

    while current_time < problem.max_time and (
        not all(r.is_done or r.is_missed for r in env.problem.requests.values())
        or current_time == 0
    ):
        if current_time == 0:
            new_requests = problem.requests
        else:
            new_requests = revealer.get_new_requests()
            problem.requests.update(new_requests)
            env.problem.requests.update(new_requests)

        obs = {
            "problem": problem,
            "new_requests": new_requests,
            "current_time": current_time,
        }

        actions = hgs.get_action(obs)
        problem, info = env.step(actions)

        current_time += 1
        revealer.current_time_step = current_time

    end = time.perf_counter()

    # Ergebnisse extrahieren
    summary = hgs.get_summary()
    summary.update({
        "problem": os.path.basename(problem_file),
        "seed": seed,
        "p_a": p_a,
        "iterations": iterations,
        "runtime": round(end - start, 1),
        "finished": len(env.finished_requests),
        "missed": len(env.missed_requests),
    })

    # Logs hinzufügen
    result_entry = {
        "summary": summary,
        "logs": hgs.solution_log_exp1,  # alle Logs für dieses Experiment
    }

    return result_entry


if __name__ == "__main__":
    # Ordner für Ergebnisse im aktuellen Verzeichnis des Skripts
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Zeitstempel für eindeutigen Dateinamen
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = os.path.join(results_dir, f"exp_ff1_{timestamp}.json")

    problem_files = [
        "r103-0.1_nv25.txt",
    ]
    seeds = [42]
    p_as = [0.8]
    iterations = [500]

    all_results = []

    for problem in problem_files:
        for seed in seeds:
            for p_a in p_as:
                for iters in iterations:
                    result = run_instance(problem, seed, p_a, iters)
                    all_results.append(result)

    # Am Ende alles einmalig in JSON schreiben
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"[DONE] Results saved to {outpath}")
