import os
import copy
import time

import argparse
from src.dvrptw_env import DVRPTW_Env
from src.generator.requestRevealer import StochasticRequestRevealer
from src.problem.parser import parse_vrptw_txt
from src.problem.problem import Problem

from src.algorithm.baseline import Baseline


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run Baseline")
    parser.add_argument("--problem_name", type=str, required=True, help="Number of vehicles to simulate")
    parser.add_argument("--seed", type=int, required=False, help="seed for replicability")
    parser.add_argument("--render", type=bool, required=False, help="whether or not we want to render the results")
    parser.add_argument("--dlevel", type=float, required=False, help="determines the dynamicity level")

    args = parser.parse_args()

    config = {
        "problem_name": args.problem_name,
        "seed": args.seed,
        "render": args.render,
        "dlevel": args.dlevel
    }
    return config

def main():
    config = parse_arguments()

    complete_problem = parse_vrptw_txt(config["problem_name"])
    seed = config.get("seed", 42)
    render = config.get("render", False)
    dlevel = config.get("dlevel", False)

    # create the StochasticRequestRevealer using the args
    req_revealer = StochasticRequestRevealer(requests_dict=copy.deepcopy(complete_problem.requests), dynamicity_level=dlevel, seed=seed)

    # Get the current problem - that will overwrite the old problem which is no problem - else use deepcopy
    # Just using that to change the name
    current_problem = complete_problem
    del complete_problem

    current_problem.requests = req_revealer.get_new_requests()

    # Initialise the environment
    env = DVRPTW_Env(problem=current_problem, policy=Baseline(), render=render)

    # Start the simulation
    done_or_missed_requests = []
    current_time = 0

    start = time.perf_counter()

    while len(done_or_missed_requests) < len(current_problem.requests) and current_time < current_problem.max_time:
        if current_time != 0:
            # check whether there are any new requests
            new_requests = req_revealer.get_new_requests()
            current_problem.requests.update(new_requests)

        # Get actions and step
        current_problem, infos = env.step(current_problem)

        # Increment the current_time
        current_time += 1
        req_revealer.current_time_step = current_time
        env.current_time = current_time


    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.4f} seconds")
    print("done")

if __name__ == "__main__":
    main() 