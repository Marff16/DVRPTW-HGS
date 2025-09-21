import os
import time
import traceback
from src.problem.parser import parse_vrptw_txt
from src.generator.requestRevealer import StochasticRequestRevealer
from src.dvrptw_env import DVRPTW_Env
from src.algorithm.HGS import HGS


def run_instance(
    problem_file,
    seed,
    iterations,
    p_a=0.8,
    log_exp1=False,
    log_exp2=False,
    log_exp3=False,
    time_threshold=30,
    capacity_threshold=0.4,
    commits=None,
):
    """
    Runs a single experiment instance with HGS.

    Args:
        problem_file: Pfad zur Instanzdatei
        seed: Zufallssamen
        iterations: Anzahl Iterationen
        p_a: Aktivitäts-Wahrscheinlichkeit (exp1)
        log_exp1, log_exp2, log_exp3: Flags für Experimente
        time_threshold, capacity_threshold: Schwellenwerte (exp2/3)

    Returns:
        dict mit summary und logs (oder error-Info falls Exception)
    """
    try:
        # Problem parsen
        problem = parse_vrptw_txt(problem_file, is_experiment=True)

        # Revealer
        revealer = StochasticRequestRevealer(problem.requests, dynamicity_level=0.0, seed=seed)
        problem.requests = revealer.get_new_requests()

        # HGS konfigurieren
        hgs = HGS(
            problem,
            seed=seed,
            p_a=p_a,
            stopping_criterion=0,
            iterations=iterations,
            log_exp1=log_exp1,
            log_exp2=log_exp2,
            log_exp3=log_exp3,
            time_threshold=time_threshold,
            capacity_threshold=capacity_threshold,
            init_commits=commits,
        )

        # Environment
        env = DVRPTW_Env(problem, render=False)

        current_time = 0
        start = time.perf_counter()

        while current_time < problem.max_time and (
            not all(r.is_done or r.is_missed for r in env.problem.requests.values()) or current_time == 0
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

        # Summary
        summary = hgs.get_summary()
        summary.update({
            "problem": os.path.basename(problem_file),
            "seed": seed,
            "p_a": hgs.p_a,
            "p_na": round(1 - hgs.p_a, 1),
            "tightness_threshold": time_threshold,
            "capacity_threshold": capacity_threshold,
            "iterations": iterations,
            "runtime": round(end - start, 1),
            "finished": len(env.finished_requests),
            "missed": len(env.missed_requests),
            "solution_routes": hgs.current_routes,
            "solution_cost": hgs.current_solution.best.distance_cost()/10,
            "solution_num_vehicles": hgs.current_solution.best.num_trips(),
            "accumulated_delays": hgs.get_sum_all_delays(),
        })

        # Logs je nach Flag
        if log_exp1:
            logs = hgs.solution_log_exp1
        elif log_exp2:
            logs = hgs.solution_log_exp2
        elif log_exp3:
            logs = hgs.solution_log_exp3
        else:
            logs = []

        result_entry = {"summary": summary, "logs": logs}
        print(f"[DONE] {summary['problem']} | iters={iterations} | p_a={hgs.p_a}")
        return result_entry

    except Exception as e:
        # Falls etwas schiefgeht: Fehler-Info speichern
        tb = traceback.format_exc()
        print(f"[ERROR] {problem_file} failed: {e}")
        return {
            "summary": {
                "problem": os.path.basename(problem_file),
                "seed": seed,
                "iterations": iterations,
                "error": str(e),
            },
            "logs": [],
            "traceback": tb,
        }
