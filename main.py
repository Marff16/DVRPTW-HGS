import os
import copy
import time

import argparse
from src.dvrptw_env import DVRPTW_Env
from src.generator.requestRevealer import StochasticRequestRevealer
from src.problem.parser import parse_vrptw_txt
from src.problem.problem import Problem

from src.algorithm.baseline import Baseline
from src.algorithm.PyVRP import PyVRP


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run Baseline")
    parser.add_argument("--problem_name", type=str, required=True, help="Number of vehicles to simulate")
    parser.add_argument("--policy", type=int, required=False, help="Which policy will be used")
    parser.add_argument("--seed", type=int, required=False, help="seed for replicability")
    parser.add_argument("--render", type=int, required=False, help="whether or not we want to render the results")
    parser.add_argument("--dlevel", type=float, required=False, help="determines the dynamicity level")


    args = parser.parse_args()

    config = {
        "problem_name": args.problem_name,
        "policy": args.policy if args.policy is not None and args.policy in [0, 1, 2] else 0,
        "seed": args.seed if args.seed is not None else 42,
        "render": True if args.render == 1 else False,
        "dlevel": args.dlevel if args.dlevel is not None else 0.0,
    }
    return config

def main():
    print("""
    Options are: 
    --problem_name: See instances folder
    --policy = (0 - baseline, 1 - PyVRP, 2 - MACS-VRPTW) 
    --seed = int
    --render = bool 
    --dlevel = float in [0,1]
    """)
    config = parse_arguments()

    complete_problem = parse_vrptw_txt(config["problem_name"])
    policy = config["policy"]
    seed = config["seed"]
    render = config["render"]
    dlevel = config["dlevel"]

    # create the StochasticRequestRevealer using the args
    req_revealer = StochasticRequestRevealer(requests_dict=copy.deepcopy(complete_problem.requests), dynamicity_level=dlevel, seed=seed)

    # Use this for the looping argument
    amount_requests_total = len(complete_problem.requests)

    # Get the current problem - that will overwrite the old problem which is no problem - else use deepcopy
    # Just using that to change the name
    current_problem = complete_problem
    del complete_problem

    current_problem.requests = req_revealer.get_new_requests()

    # Initialise the environment
    env = DVRPTW_Env(problem=current_problem, policy_version=policy, render=render)

    # Start the simulation
    done_or_missed_requests = []
    current_time = 0

    start = time.perf_counter()

    while len(done_or_missed_requests) < amount_requests_total and current_time < current_problem.max_time :
        if current_time == 0:
            new_requests = current_problem.requests
        else:
            # check whether there are any new requests
            new_requests = req_revealer.get_new_requests()
            current_problem.requests.update(new_requests)

        # Get actions and step
        obs = {"problem": current_problem, "new_requests": new_requests}
        current_problem, infos = env.step(obs)

        # Increment the current_time
        current_time += 1
        req_revealer.current_time_step = current_time
        env.current_time = current_time


    end = time.perf_counter()
    missed_requests = infos["missed_requests"]
    finished_requests = infos["finished_requests"]

    print(f"Finished Deliveries: {len(finished_requests)}")
    print(f"Missed Deliveries: {len(missed_requests)}")
    print(f"Elapsed time: {end - start:.4f} seconds")

    print("done")

if __name__ == "__main__":
    main() 