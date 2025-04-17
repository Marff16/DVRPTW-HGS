import os
import copy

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

    args = parser.parse_args()

    config = {
        "problem_name": args.problem_name
    }
    return config

def main():
    config = parse_arguments()

    complete_problem = parse_vrptw_txt(config["problem_name"])
    seed = config.get("seed", 42)

    # create the StochasticRequestRevealer using the args
    req_revealer = StochasticRequestRevealer(requests_dict=copy.deepcopy(complete_problem.requests), seed=seed)

    # Get the current problem - that will overwrite the old problem which is not problem - else use deepcopy
    current_problem = complete_problem
    del complete_problem

    current_problem.requests = req_revealer.reveal_initial_requests(amount=20)

    # Initialise the environment
    env = DVRPTW_Env(current_problem, Baseline())

    # Start the simulation
    done_or_missed_requests = []
    current_time = 0

    while len(done_or_missed_requests) < len(current_problem.requests) and current_time < current_problem.max_time:
        if current_time != 0:
            # check whether there are any new requests
            current_problem.requests.update(req_revealer.get_new_requests())

        # Get actions and step
        current_problem, infos = env.step(current_problem)


        current_time += 1



    print("done")

if __name__ == "__main__":
    main() 