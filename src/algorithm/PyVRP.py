import matplotlib.pyplot as plt
import os
from tabulate import tabulate
from vrplib import read_solution

from pyvrp import Model, read
from pyvrp.plotting import (
    plot_coordinates,
    plot_instance,
    plot_result,
    plot_route_schedule,
)

from pyvrp.stop import MaxIterations, MaxRuntime

from src.problem.problem import Problem


class PyVRP():

    def __init__(self, obs, seed=None):
        self.problem = obs
        self.export_to_vrptw(obs, filepath=r"C:\Users\marvi\PycharmProjects\Bachelorarbeit\cache\name.vrp")
        self.INSTANCE = read("cache/name.vrp", round_func="dimacs")
        self.model = Model.from_data(self.INSTANCE)
        self.seed = seed

    def get_action(self, obs, new_requests, time_step):
        self.problem = obs
        if time_step == 0:
            result = self.model.solve(stop=MaxIterations(1000), seed=42, display=False)
        else:
            # Check for new requests
            if len(new_requests) == 0:
                #for all vehicles that need action hand them the next move
                # Yet to implement #
                pass
            else:
                for req_id, req in new_requests.items():
                    self.model.add_client(
                        x=req.customer.x,
                        y=req.customer.y,
                        delivery=req.demand,
                        tw_early=req.time_window_start,
                        tw_late=req.time_window_end
                    )
                # Here we then need to figure out what to do
                # Yet to implement #
            result = None


        return result



    def export_to_vrptw(self, problem: Problem, filepath: str = None) -> str:
        all_requests = [problem.depot] + list(problem.requests.values())
        all_requests.sort(key=lambda r: r.id)

        node_lines = [f"{req.id} {int(req.customer.x)} {int(req.customer.y)}" for req in all_requests]
        demand_lines = [f"{req.id} {req.demand}" for req in all_requests]
        time_window_lines = [f"{req.id} {int(req.time_window_start)} {int(req.time_window_end)}" for req in all_requests]

        txt = (
f"""NAME : {problem.name}
TYPE : VRPTW
DIMENSION : {len(all_requests)}
VEHICLES : {len(problem.vehicles)}
CAPACITY : {next(iter(problem.vehicles.values())).capacity}
SERVICE_TIME : {problem.depot.service_time}
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
""" + "\n".join(node_lines) + """
DEMAND_SECTION
""" + "\n".join(demand_lines) + """
TIME_WINDOW_SECTION
""" + "\n".join(time_window_lines) + f"""
DEPOT_SECTION
1
-1
EOF
""")

        # Store
        if filepath:
            with open(filepath, "w") as f:
                f.write(txt)

        return txt

