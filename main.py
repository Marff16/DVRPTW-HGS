import os
import copy
import time
import imageio.v2 as imageio

import argparse
from src.dvrptw_env import DVRPTW_Env
from src.generator.requestRevealer import StochasticRequestRevealer
from src.problem.parser import parse_vrptw_txt
from src.problem.vehicle import Status

from src.algorithm.PyVRP import PyVRP
from src.algorithm.HGS import HGS

def create_video():
    images = sorted([f for f in os.listdir("frames") if f.endswith(".png")])
    image_paths = [os.path.join("frames", img) for img in images]

    with imageio.get_writer('output_video.mp4', fps=10) as writer:
        for image_path in image_paths:
            image = imageio.imread(image_path)
            writer.append_data(image)

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run Baseline")
    parser.add_argument("--problem_name", type=str, required=True, help="Number of vehicles to simulate")
    parser.add_argument("--policy", type=int, required=False, help="Which policy will be used")
    parser.add_argument("--seed", type=int, required=False, help="seed for replicability")
    parser.add_argument("--render", type=int, required=False, help="whether or not we want to render the results")
    parser.add_argument("--render_mode", type=str, required=False, help="how you want to render the results")
    parser.add_argument("--dlevel", type=float, required=False, help="determines the dynamicity level")
    parser.add_argument("--tt", type=float, required=False, help="determines the time tightness")
    parser.add_argument("--ct", type=float, required=False, help="determines the capacity tightness")
    parser.add_argument("--p_a", type=float, required=False, help="determines the pa value")


    args = parser.parse_args()

    config = {
        "problem_name": args.problem_name,
        "policy": args.policy if args.policy is not None and args.policy in [0, 1, 2, 3, 4] else 0,
        "seed": args.seed if args.seed is not None else 42,
        "render": True if args.render == 1 else False,
        "render_mode": args.render_mode if args.render_mode in ["human", "video"] else "human",
        "dlevel": args.dlevel if args.dlevel is not None else 0.0,
        "tt": args.tt if args.tt is not None else 1.0,
        "ct": args.ct if args.ct is not None else 1.0,
        "p_a": args.p_a if args.p_a is not None else 0.25,
    }
    return config

def main():
    print("""
Options are: 
--problem_name: See instances1 folder
--policy = (0 - PvVRP, 1 - HGS) 
--seed = int
--render = bool 
--render_mode = ("human", "video")
--dlevel = float in [0,1]
    """)
    config = parse_arguments()
    complete_problem = parse_vrptw_txt(config["problem_name"])
    policy = config["policy"]
    seed = config["seed"]
    render = config["render"]
    render_mode = config["render_mode"]
    dlevel = config["dlevel"]
    tt = config["tt"]
    ct = config["ct"]
    p_a = config["p_a"]

    #

    # create the StochasticRequestRevealer using the args
    req_revealer = StochasticRequestRevealer(requests_dict=copy.deepcopy(complete_problem.requests), dynamicity_level=dlevel, seed=seed)

    # Get the current problem - that will overwrite the old problem which is no problem - else use deepcopy
    # Just using that to change the name
    all_requests = complete_problem.requests
    current_problem = complete_problem
    del complete_problem

    current_problem.requests = req_revealer.get_new_requests()

    # Initialise the policy
    if policy == 0:
        policy = PyVRP(current_problem, seed)
    elif policy == 1:
        policy = HGS(current_problem, seed, p_a=p_a, time_threshold=tt, capacity_threshold=ct)
    else:
        raise Exception("Invalid policy")

    # Initialise the environment
    env = DVRPTW_Env(problem=current_problem, render=render)

    # Start the simulation
    current_time = 0

    start = time.perf_counter()

    done = float("inf")
    while current_time < current_problem.max_time and ((not all(request.is_done or request.is_missed for request in env.problem.requests.values()) or current_time == 0) or any(vehicle.was_used and vehicle.current_status != Status.DONE for vehicle in env.problem.vehicles.values())):
        if current_time == 0:
            new_requests = current_problem.requests
        else:
            # check whether there are any new requests
            new_requests = req_revealer.get_new_requests()
            current_problem.requests.update(new_requests)
            env.problem.requests.update(new_requests)

        obs = {"problem": current_problem, "new_requests": new_requests, "vehicle_arrival_time": {}, "vehicle_service_time": {}, "current_time": current_time, "max_time": current_problem.max_time}

        # Get actions and step
        actions = policy.get_action(obs)
        current_problem, info = env.step(actions)

        # Increment the current_time
        current_time += 1
        req_revealer.current_time_step = current_time

        if len(env.missed_requests) + len(env.finished_requests) == len(all_requests):
            done = current_time
        print(f"Timestep {current_time}/{current_problem.max_time}")
    end = time.perf_counter()
    missed_requests = env.missed_requests
    finished_requests = env.finished_requests

    print(f"Finished Deliveries: {len(finished_requests)}")
    print(f"Missed Deliveries: {len(missed_requests)}")
    print(f"Elapsed time: {end - start:.2f} seconds")
    print(f"All Cargo was delivered or missed at: {done}/{current_problem.max_time} time steps")
    total_time_travelled = round(policy.get_summary(policy.current_solution.best)["cost"],2)
    amount_vehicles_used = policy.get_summary(policy.current_solution.best)["nv"]
    print(f"Complete time travelled: {total_time_travelled}")
    print(f"Amount vehicles used: {amount_vehicles_used}")

    if render == True and render_mode == "video":
        create_video()

if __name__ == "__main__":
    main() 