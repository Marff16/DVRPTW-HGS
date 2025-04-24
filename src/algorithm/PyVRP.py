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
from src.problem.vehicle import Status

class PyVRP():

    def __init__(self, obs, seed=None):
        self.problem = obs
        filename = f"cache/{self.problem.name}.vrp"
        self.export_to_vrptw(obs, filepath=rf"{os.path.join(os.getcwd(), filename)}")
        self.INSTANCE = read(filename, round_func="dimacs")
        self.model = Model.from_data(self.INSTANCE)
        self.seed = seed
        self.routes = {vehicle: [None] for vehicle in self.problem.vehicles}

    def get_action(self, obs, new_requests, time_step):
        self.problem = obs
        actions = [None for vehicle in self.problem.vehicles]

        if time_step == 0:
            result = self.model.solve(stop=MaxIterations(1000), seed=42, display=True)

            # Store the initial_solution in case we need it at some point and then update the self.routes (which will be changed dynamically)



            org_solution = self.get_routes(result.best)

            # We need to fix the indices because the algo gives the vehicles new ids for the customers
            self.initial_routes = {}

            sorted_new_requests = dict(sorted(new_requests.items()))
            for vehicle_id, route in org_solution.items():
                self.initial_routes[vehicle_id] = []
                for idx in route:
                    self.initial_routes[vehicle_id].append(list(sorted_new_requests.keys())[idx-1])

            self.routes.update(self.initial_routes)

            # Get actions for the vehicles
            actions = [route[0] for route in self.routes.values()]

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


        # Remove the first stop in the routes of the vehicles that have action within this step
        self.update_routes(self.problem.vehicles, self.routes)
        return actions


    def get_routes(self, solution):
        # Initialize dictionary
        route_text = f"""{solution}"""
        routes_dict = {}

        if route_text == '':
            return routes_dict

        # Process each route line
        for line in route_text.strip().split("\n"):
            parts = line.split(":")
            route_id = int(parts[0].strip().replace("Route #", ""))
            clients = list(map(int, parts[1].strip().split()))

            # Route start at index 1 but vehicles at 0 -> route_id - 1

            routes_dict[route_id-1] = clients
        return routes_dict

    def update_routes(self, vehicles, routes_dict):
        for vehicle_id, routes in routes_dict.items():
            if routes != [None] and vehicles[vehicle_id].current_status == Status.IDLE:  # Ensure the routes list is not exactly [None] and that we only pop routes of vehicles than are IDLE
                if routes:  # Ensure the list is not empty
                    routes.pop(0)  # Remove the first route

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

