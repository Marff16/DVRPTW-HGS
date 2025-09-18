import matplotlib.pyplot as plt
import os
import copy
import math
from tabulate import tabulate
from vrplib import read_solution

from pyvrp import Model, read
from pyvrp._pyvrp import ProblemData, VehicleType
from pyvrp.plotting import (
    plot_coordinates,
    plot_instance,
    plot_result,
    plot_route_schedule,
)

from pyvrp.stop import MaxIterations, MaxRuntime

from src.problem import vehicle
from src.problem.problem import Problem
from src.problem.vehicle import Status

class PyVRP():

    def with_ready_times(self, data: ProblemData, problem) -> ProblemData:
        """
        Ersetzt die VehicleTypes in einem ProblemData durch Gruppen nach ready_time
        aus problem.vehicles.
        """
        old_vt = data.vehicle_types()[0]

        # Fahrzeuge nach ready_time gruppieren
        groups: dict[int, list] = {}
        for veh in problem.vehicles.values():
            rt = getattr(veh, "ready_time", 0)
            groups.setdefault(rt, []).append(veh)

        new_types = []
        for rt, vehs in groups.items():
            vt = VehicleType(
                num_available=len(vehs),
                capacity=old_vt.capacity,
                start_depot=old_vt.start_depot,
                end_depot=old_vt.end_depot,
                fixed_cost=old_vt.fixed_cost,
                tw_early=rt * 10,  # <- Ready Time hier setzen, wegen DIMACS * 10
                tw_late=old_vt.tw_late,
                max_duration=old_vt.max_duration,
                max_distance=old_vt.max_distance,
                unit_distance_cost=old_vt.unit_distance_cost,
                unit_duration_cost=old_vt.unit_duration_cost,
                profile=old_vt.profile,
                start_late=old_vt.start_late,
                initial_load=old_vt.initial_load,
                reload_depots=old_vt.reload_depots,
                max_reloads=old_vt.max_reloads,
                name=f"{old_vt.name}_rt{rt}",
            )
            new_types.append(vt)

        # Neues ProblemData mit den gepatchten VehicleTypes
        return ProblemData(
            clients=data.clients(),
            depots=data.depots(),
            vehicle_types=new_types,
            distance_matrices=data.distance_matrices(),
            duration_matrices=data.duration_matrices(),
            groups=data.groups(),
        )

    def __init__(self, obs, seed=None):
        self.problem = obs
        filename = f"cache/{self.problem.name}.vrp"
        self.export_to_vrptw(obs, filepath=rf"{os.path.join(os.getcwd(), filename)}")
        self.INSTANCE = read(filename, round_func="dimacs")
        # Ready Times direkt ins ProblemData einfügen
        self.INSTANCE_2 = self.with_ready_times(self.INSTANCE, self.problem)

        self.model = Model.from_data(self.INSTANCE)
        self.model = Model.from_data(self.INSTANCE_2)

        self.seed = seed
        self.routes = {vehicle: [None] for vehicle in self.problem.vehicles}
        self.time_step = 0

    def get_action(self, obs):
        # Gather info from obs
        self.problem = obs["problem"]
        new_requests = obs["new_requests"]
        self.vehicle_arrival_time = obs["vehicle_arrival_time"]
        self.vehicle_service_time = obs["vehicle_service_time"]

        actions = [None for vehicle in self.problem.vehicles]

        if self.time_step == 0:
            # Can also use MaxRuntime(1) for 1 second e.g
            result = self.model.solve(stop=MaxIterations(1000), seed=42, display=False)

            # Store the initial_solution in case we need it at some point and then update the self.routes (which will be changed dynamically)
            org_solution = self.get_routes(result.best)

            # We need to fix the indices because the algo gives the vehicles new ids for the customers
            self.initial_routes = {}

            sorted_new_requests = dict(sorted(new_requests.items()))
            for vehicle_id, route in org_solution.items():
                self.initial_routes[vehicle_id] = []
                for idx in route:
                    self.initial_routes[vehicle_id].append(list(sorted_new_requests.keys())[idx-1])

            # Add the depot to the route
            for vehicle_id, route in self.initial_routes.items():
                if route is not None:
                    self.initial_routes[vehicle_id].append(0)

            # paste the initial_routes into routes which is our temporary storage that we will update each step
            self.routes.update(copy.deepcopy(self.initial_routes))

            # Get actions for the vehicles
            actions = [route[0] for route in self.routes.values()]

        else:
            # Check for new requests
            if len(new_requests) == 0:
                #for all vehicles that need action hand them the next move
                # Yet to implement #
                pass
            else:
                self.greedy_insert_feasible_requests(new_requests)

        for vehicle_id, routes in self.routes.items():
            if routes != [None] and self.problem.vehicles[vehicle_id].current_status == Status.IDLE:
                if routes:
                    actions[vehicle_id] = routes[0]

        # Remove the first stop in the routes of the vehicles that have action within this step
        self.update_routes(self.problem.vehicles, self.routes)
        self.time_step += 1
        return actions

    def greedy_insert_feasible_requests(self, new_requests):
        request_mapping = {}

        # First add all new clients
        for req_id, req in new_requests.items():
            self.model.add_client(
                x=req.customer.x,
                y=req.customer.y,
                delivery=req.demand,
                tw_early=req.time_window_start,
                tw_late=req.time_window_end
            )
            request_mapping[req_id] = req

        for req_id, req in request_mapping.items():
            best_cost = float("inf")
            best_vehicle = None
            best_position = None

            for vehicle in self.problem.vehicles.values():
                if vehicle.current_status == Status.IDLE and vehicle.was_used:
                    break
                vehicle_id = vehicle.id
                # First check the vehicles that are currently not at the depot
                if vehicle.current_status == Status.IDLE and vehicle.x == self.problem.depot.customer.x and vehicle.y == self.problem.depot.customer.y:
                    continue

                current_route = self.routes[vehicle_id]
                # Try to fit it into the remaining route
                for i in range(0, len(current_route) + 1):
                    new_route = current_route[:i] + [req_id] + current_route[i:]
                    travel_cost = self.is_route_feasible(vehicle, new_route)
                    if travel_cost != float("inf"):
                        cost = travel_cost
                        if cost < best_cost:
                            best_cost = cost
                            best_vehicle = vehicle_id
                            best_position = i

            if best_vehicle is not None and best_position is not None:
                self.routes[best_vehicle].insert(best_position, req_id)
            else:
                # Route is corrupted by any insertion so we use a need vehicle
                for vehicle in self.problem.vehicles.values():
                    if vehicle.current_status == Status.IDLE and vehicle.x == self.problem.depot.customer.x and vehicle.y == self.problem.depot.customer.y:
                        self.routes[vehicle.id] = [req_id, self.problem.depot.id]
                        break


    #--------------------------HELPER METHODS----------------------------#

    def is_route_feasible(self, vehicle, route):
        # Assuming we can't cancel the customer we are currently approaching
        request_id = self.vehicle_arrival_time[vehicle.id]["request_id"]
        if request_id == 0:
            request = self.problem.depot
        else:
            request = self.problem.requests[request_id]

        # Only different for IDLE
        current_x = request.customer.x
        current_y = request.customer.y

        # Keep track of the service time
        service_time = request.service_time

        if vehicle.current_status == Status.DRIVING:
            start_time = self.vehicle_arrival_time[vehicle.id]["time_of_arrival"] + request.service_time
            load = vehicle.capacity - request.demand
        elif vehicle.current_status == Status.SERVICE:
            start_time = self.vehicle_service_time[vehicle.id]["time_of_completion"]
            load = vehicle.capacity - request.demand
        elif vehicle.current_status == Status.WAITING:
            start_time = request.time_window_start + request.service_time
            load = vehicle.capacity - request.demand
        else:
            # IDLE
            current_x = vehicle.x
            current_y = vehicle.y
            start_time = self.time_step
            load = vehicle.capacity
            service_time = 0

        time = start_time
        for req_id in route:
            if req_id is None:
                continue
            if req_id == 0:
                req = self.problem.depot
            else:
                req = self.problem.requests[req_id]
            travel_time = math.ceil(math.dist((current_x, current_y), (req.customer.x, req.customer.y)))
            time += travel_time
            if time > req.time_window_end:
                return float("inf")

            time_waiting_or_serving = max(time, req.time_window_start) + req.service_time
            time = time_waiting_or_serving
            service_time += time_waiting_or_serving

            load -= req.demand
            if load < 0:
                return float("inf")

            current_x = req.customer.x
            current_y = req.customer.y

        # We have to exclude that since we only care for travelling costs
        return time - service_time

    def evaluate_route_cost(self, vehicle_id, route):
        vehicle = self.problem.vehicles[vehicle_id]
        time = vehicle.current_time
        load = vehicle.capacity
        current_x = vehicle.current_location.x
        current_y = vehicle.current_location.y
        total_cost = 0
        for i, req_id in enumerate(route):
            if req_id is None:
                continue
            req = self.problem.requests[req_id]
            distance = ((current_x - req.customer.x) ** 2 + (current_y - req.customer.y) ** 2) ** 0.5
            time += distance
            if time > req.time_window_end:
                return float("inf")
            time = max(time, req.time_window_start) + req.service_duration
            load -= req.demand
            if load < 0:
                return float("inf")
            total_cost += distance

            current_x = req.customer.x
            current_y = req.customer.y

        return total_cost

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
        time_window_lines = [f"{req.id} {int(req.time_window_start)} {int(req.time_window_end)}" for req in
                             all_requests]
        service_time_lines = [f"{req.id} {int(req.service_time)}" for req in all_requests]

        txt = (
f"""NAME : {problem.name}
TYPE : VRPTW
DIMENSION : {len(all_requests)}
VEHICLES : {len(problem.vehicles)}
CAPACITY : {problem.vehicle_capacity}
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
""" + "\n".join(node_lines) + """
DEMAND_SECTION
""" + "\n".join(demand_lines) + """
TIME_WINDOW_SECTION
""" + "\n".join(time_window_lines) + """
SERVICE_TIME_SECTION
""" + "\n".join(service_time_lines) + f"""
DEPOT_SECTION
1
-1
EOF
""")

        if filepath:
            # Create the directory if it doesn’t exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)

            with open(filepath, "w") as f:
                f.write(txt)

        return txt


