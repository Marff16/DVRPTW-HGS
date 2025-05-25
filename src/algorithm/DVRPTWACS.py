# Algorithm proposed by Necula et al.
import math
import random
from collections import defaultdict

class DVRPTWACS:
    def __init__(self, problem, seed=None, time_slice_duration=100):
        self.problem = problem

        self.seed = seed

        self.max_time = problem.max_time
        self.time_slice_duration = time_slice_duration
        self.amount_slices = math.ceil(self.max_time/self.time_slice_duration)
        self.time_slices = []

        self.best_solution = None
        self.commited_nodes = []
        self.tours = {vehicle_id: [0] for vehicle_id in self.problem.vehicles}
        self.request_started = {req_id: float("inf") for req_id in self.problem.requests}
        self.capacities = {vehicle_id: self.problem.vehicles[0].capacity for vehicle_id in self.problem.vehicles}

    def metric(self, i, j):
        # Some info we need - if i == 0 we're still at the depot and bi, ti = 0
        bi = self.request_started[i] if i != 0 else 0
        ti = self.problem.requests[i].service_time if i != 0 else 0

        sj = self.problem.requests[j].time_window_start
        fj = self.problem.requests[j].time_window_end

        dij = self.problem.distance(i, j)

        # tmp = bi + ti + dij is used twice
        # time when we arrive at j
        tmp = bi + ti + dij

        # Start time of Request j (bj)
        # bj = max(sj, bi + ti + dij )
        bj = max(sj, tmp)
        self.request_started[j] = bj

        # difference between beginning of service at j and completion at i
        # Tij = bj − (bi+ti)
        Tij = bj - (bi + ti)

        # urgency of delivery to customer j
        # uij = fj − (bi + ti + dij)
        uij = fj - tmp

        return 0.4 * dij + 0.4 * Tij + 0.2 * uij

    def is_feasible_to_insert(self, i, j, capacity):
        start_time = self.request_started[i] if i != 0 else 0
        service_time = self.problem.requests[i].service_time if i != 0 else 0
        distance = self.problem.distance(i, j)

        if start_time + service_time + distance <= self.problem.requests[j].time_window_end and capacity - self.problem.requests[j].demand >= 0:
            return True
        return False

    def get_initial_routes(self):
        # Calculate all routes based on the metric
        unassigned_requests = set(self.problem.requests.keys())

        for vehicle in self.problem.vehicles:
            # Create a first feasible route starting at the depot
            i = 0
            capacity_left = self.problem.vehicles[0].capacity

            while True:
                # As long as there are feasible request insert them
                feasible_requests = []

                for j in unassigned_requests:
                    # Get all feasible inserts
                    i = self.tours[vehicle][-1]
                    if self.is_feasible_to_insert(i, j, capacity_left):
                        cost = self.metric(i, j)
                        feasible_requests.append((j, cost))

                if not feasible_requests:
                    break  # break so we start over with the next vehicle

                # Choose best next request regarding our metric
                next_request, _ = min(feasible_requests, key=lambda x: x[1])
                self.tours[vehicle].append(next_request)
                capacity_left -= self.problem.requests[next_request].demand  # Reduce capacity
                unassigned_requests.remove(next_request)



    def get_action(self, obs):
        # Get all necessary info
        self.problem = obs["problem"]
        current_time = obs["current_time"]

        self.get_initial_routes()

        vehicle_actions = {vehicle_id: None for vehicle_id in self.problem.vehicles}


        return vehicle_actions




