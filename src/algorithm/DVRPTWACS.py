# Algorithm proposed by Necula et al.
import math
import random
from collections import defaultdict
from src.problem.vehicle import Status

class DVRPTWACS:
    def __init__(self, problem, seed, time_slice_duration=1):
        self.problem = problem
        self.time_slice_duration = time_slice_duration
        self.planner = Planner(problem, time_slice_duration)
        self.optimizer = Optimizer(problem)

        self.current_requests = []

        self.seed = seed

    def get_action(self, obs):
        self.problem = obs["problem"]
        current_time = obs["current_time"]

        self.planner.update_problem(self.problem)
        self.optimizer.update_problem(self.problem)

        self.planner.update_time(current_time)


        if current_time == 0:
            available_requests = self.planner.get_available_requests()
            self.current_requests = available_requests
            self.planner.get_initial_routes()
        else:
            # Taking into account the current time, the planner repeatedly
            # verifies whether a new time slice began.
            if self.planner.is_new_time_slice():
                available_requests_updated = self.planner.get_available_requests()
                new_requests = [req for req in available_requests_updated if req not in self.current_requests]
                self.current_requests = available_requests_updated

                # the planner checks:

                # 1) if there are new nodes that became available in the meantime, during the last time slice
                # and
                # 2) if there are new nodes that must be committed.

                nodes_to_commit = self.planner.nodes_to_commit()
                if new_requests or nodes_to_commit:

                    # If one of these two conditions is met, the planner stops the execution of the ACS
                    # based algorithm, since the problem definition has changed.

                    if new_requests:
                        # if condition 1) holds, the list of available customer requests is updated and the new available nodes are added in the tours of Sbest
                        # by adopting the insertion technique
                        self.planner.get_routes(new_requests)

                    if nodes_to_commit:
                        self.planner.commit_nodes()

        best_tours = self.optimizer.ant_colony_optimization(
            self.current_requests,
            self.planner.tours,
            self.planner.request_started,
            self.planner.capacities,
        )
        self.planner.tours = best_tours

        # self.planner.tours = best_tours

        return self.planner.compute_vehicle_actions()

class Planner:
    def __init__(self, problem, time_slice_duration):
        self.problem = problem
        self.time_slice_duration = time_slice_duration
        self.max_time = problem.max_time
        self.num_slices = math.ceil(self.max_time / time_slice_duration)
        self.previous_slice = 0

        self.tours = {v_id: [0] for v_id in problem.vehicles}
        self.tour_tightness = {v_id: float("inf") for v_id in problem.vehicles}

        self.capacities = {v_id: self.problem.vehicles[0].capacity for v_id in problem.vehicles}
        self.request_started = {rid: float("inf") for rid in problem.requests}
        self.commited_nodes = []
        self.current_time = 0
        self.tau0 = float("inf")

    def update_problem(self, problem):
        self.problem = problem

    def update_time(self, current_time):
        self.current_time = current_time
        self.current_slice = current_time // self.time_slice_duration

    def is_new_time_slice(self):
        if self.current_slice != self.previous_slice:
            self.previous_slice = self.current_slice
            return True
        return False

    def get_available_requests(self):
        return {
            rid: req for rid, req in self.problem.requests.items()
            if req.available_time <= self.current_time and rid not in self.commited_nodes
        }

    def nodes_to_commit(self):
        for vehicle, route in self.tours.items():
            for node in route[1:]:
                bj = self.request_started.get(node, float("inf"))
                if bj <= (self.current_slice + 1) * self.time_slice_duration:
                    if node not in self.commited_nodes:
                        return True
        return False


    def commit_nodes(self):
        for vehicle, route in self.tours.items():
            for node in route[1:]:
                bj = self.request_started.get(node, float("inf"))
                if bj <= (self.current_slice + 1) * self.time_slice_duration:
                    if node not in self.commited_nodes:
                        self.commited_nodes.append(node)

    def get_initial_routes(self):
        unassigned = set(self.problem.requests.keys())

        distance_travelled = 0
        num_requests = len(self.problem.requests)

        for vehicle in self.problem.vehicles:
            while True:
                feasible = []
                i = self.tours[vehicle][-1]
                for j in unassigned:
                    if self._is_feasible(i, j, self.capacities[vehicle]):
                        cost = self._metric(i, j)
                        feasible.append((j, cost))

                if not feasible:
                    break
                next_request, _ = min(feasible, key=lambda x: x[1])
                self.tours[vehicle].append(next_request)

                request_i = self.problem.requests[i] if i != 0 else self.problem.depot

                request_start_i = self.request_started[i] if i != 0 else 0
                service_time_i =  request_i.service_time
                driving_cost = self.problem.distance(i, next_request)

                self.request_started[next_request] = max(request_start_i + service_time_i + driving_cost, self.problem.requests[next_request].time_window_start)

                # Update tour tightness
                time_window_end = self.problem.requests[next_request].time_window_end
                start_time = self.request_started[next_request]
                tightness = time_window_end - start_time

                self.tour_tightness[vehicle] = tightness if tightness < self.tour_tightness[vehicle] else self.tour_tightness[vehicle]
                self.capacities[vehicle] -= self.problem.requests[next_request].demand

                distance_travelled += driving_cost
                unassigned.remove(next_request)

        self.tau0 = 1/(distance_travelled * num_requests)

    def get_routes(self, requests):
        unrouted = set(requests)
        depot_id = 0

        while unrouted:
            best_u = None
            best_insertion = None
            best_c2_score = float("inf")

            for u in unrouted:
                best_score_u = float("inf")
                best_pos_u = None
                best_vehicle = None

                for vehicle_id, route in self.tours.items():
                    for k in range(1, len(route)):
                        is_feasible = True
                        i = route[k - 1]
                        j = route[k]

                        if j in self.commited_nodes:
                            continue

                        # Compute c11(i, u, j)
                        diu = self.problem.distance(i, u)
                        duj = self.problem.distance(u, j)
                        dij = self.problem.distance(i, j)
                        c11 = diu + duj - dij

                        # Estimate new bj after insertion
                        bi = self.request_started[i] if i != depot_id else 0
                        ti = self.problem.requests[i].service_time if i != depot_id else 0
                        bj = self.request_started[j]
                        new_arrival_u = bi + ti + diu
                        start_u = max(self.problem.requests[u].time_window_start, new_arrival_u)
                        finish_u = start_u + self.problem.requests[u].service_time
                        arrival_j = finish_u + self.problem.distance(u, j)
                        new_bj = max(self.problem.requests[j].time_window_start, arrival_j)

                        # Compute c12(i, u, j)
                        c12 = new_bj - bj
                        c1 = 0.1 * c11 + 0.9 * c12

                        # Check whether we can insert u without causing infeasibility issues further within the route
                        is_feasible = self._is_feasible_to_route(vehicle_id, c12)

                        if is_feasible:
                            # Check whether we can insert u at the current nodes
                            if new_bj <= self.problem.requests[j].time_window_end:
                                if c1 < best_score_u:
                                    best_score_u = c1
                                    best_pos_u = k
                                    best_vehicle = vehicle_id
                                    tightness = c12

                # Calculate c2 for best position
                if best_vehicle is not None:
                    d0u = self.problem.distance(depot_id, u)
                    c2 = 2.0 * d0u - best_score_u

                    if c2 < best_c2_score:
                        best_c2_score = c2
                        best_u = u
                        best_insertion = (best_vehicle, best_pos_u)

            # 3. Insertion is possible
            if best_u is not None:
                vehicle_id, pos = best_insertion
                self.tours[vehicle_id].insert(pos, best_u)
                self.tour_tightness[vehicle_id] -= tightness
                unrouted.remove(best_u)
                self._recompute_start_times(vehicle_id)
                self.capacities[vehicle_id] -= self.problem.requests[best_u].demand
            else:
                # 4. Insertion was not possible → start new tour
                distance_travelled = 0
                nodes_to_insert = list(unrouted)
                num_vehicles = 0

                while unrouted:
                    vehicle = self.get_first_unused_vehicle_id()
                    num_vehicles += 1
                    while True:
                        feasible = []
                        i = self.tours[vehicle][-1]
                        for j in unrouted:
                            if self._is_feasible(i, j, self.capacities[vehicle]):
                                cost = self._metric(i, j)
                                feasible.append((j, cost))

                        if not feasible:
                            break
                        next_request, _ = min(feasible, key=lambda x: x[1])
                        self.tours[vehicle].append(next_request)

                        request_i = self.problem.requests[i] if i != 0 else self.problem.depot

                        request_start_i = self.request_started[i] if i != 0 else 0
                        service_time_i = request_i.service_time
                        driving_cost = self.problem.distance(i, next_request)

                        self.request_started[next_request] = request_start_i + service_time_i + driving_cost

                        # Update tour tightness
                        time_window_end = self.problem.requests[next_request].time_window_end
                        start_time = self.request_started[next_request]
                        tightness = time_window_end - start_time

                        self.tour_tightness[vehicle] = tightness if tightness < self.tour_tightness[vehicle] else \
                        self.tour_tightness[vehicle]
                        self.capacities[vehicle] -= self.problem.requests[next_request].demand

                        distance_travelled += driving_cost
                        unrouted.remove(next_request)
                print(f"Integrated {nodes_to_insert} succesfully using {num_vehicles} causing costs of: {distance_travelled}")

    def _recompute_start_times(self, vehicle_id):
        route = self.tours[vehicle_id]
        current_time = 0

        for idx in range(1, len(route)):
            i = route[idx - 1]
            j = route[idx]

            service_i = self.problem.requests[i].service_time if i != 0 else 0
            travel = self.problem.distance(i, j)
            arrival = current_time + service_i + travel
            start = max(self.problem.requests[j].time_window_start, arrival)
            self.request_started[j] = start
            current_time = start

    def compute_vehicle_actions(self):
        actions = {}
        for vehicle_id, route in self.tours.items():
            if self.problem.vehicles[vehicle_id].current_status == Status.IDLE and route:
                if route[0] == 0:
                    # Skip depot
                    route = route[1:]

                for node in route:
                    if node not in self.commited_nodes:
                        actions[vehicle_id] = node
                        self.commited_nodes.append(node)
                        break
                else:
                    actions[vehicle_id] = None
            else:
                actions[vehicle_id] = None  # no action since we're still driving
        return actions

    def get_first_unused_vehicle_id(self):
        i = 0
        while i in self.tours and self.tours[i] != [0]:
            i += 1
        return i

    def _metric(self, i, j):
        bi = self.request_started[i] if i != 0 else 0
        ti = self.problem.requests[i].service_time if i != 0 else 0
        sj = self.problem.requests[j].time_window_start
        fj = self.problem.requests[j].time_window_end
        dij = self.problem.distance(i, j)
        tmp = bi + ti + dij
        bj = max(sj, tmp)
        Tij = bj - (bi + ti)
        uij = fj - tmp
        return 0.4 * dij + 0.4 * Tij + 0.2 * uij

    def _is_feasible(self, i, j, capacity):
        start = self.request_started[i] if i != 0 else 0
        service = self.problem.requests[i].service_time if i != 0 else 0
        arrival = start + service + self.problem.distance(i, j)
        diff_arrival = self.problem.requests[j].time_window_end - arrival

        return diff_arrival >= 0 and capacity >= self.problem.requests[j].demand

    def _is_feasible_to_route(self, vehicle_id, delay):
        # tour tightness is the max value a tour can be delayed to still be feasible
        return delay <= self.tour_tightness[vehicle_id]

class Optimizer:
    def __init__(self, problem):
        self.problem = problem

    def update_problem(self, problem):
        self.problem = problem

    def ant_colony_optimization(self, available_requests, initial_tours, request_started, capacities):
        num_ants = 10
        alpha = 1.0
        beta = 2.0
        rho = 0.1
        q0 = 0.9

        tau = defaultdict(lambda: defaultdict(lambda: 1.0))
        best_tour = None
        best_distance = float("inf")

        for _ in range(30):
            for _ in range(num_ants):
                ant_tours = {v: [0] for v in self.problem.vehicles}
                visited = set()
                caps = capacities.copy()
                rs = {rid: 0 if rid == 0 else float("inf") for rid in self.problem.requests}

                for vehicle in self.problem.vehicles:
                    while True:
                        current = ant_tours[vehicle][-1]
                        candidates = []
                        for rid, req in available_requests.items():
                            if rid in visited:
                                continue
                            if self._is_feasible(current, rid, caps[vehicle], rs):
                                heuristic = 1.0 / (self._metric(current, rid, rs) + 1e-6)
                                desirability = tau[current][rid] ** alpha * heuristic ** beta
                                candidates.append((rid, desirability))

                        if not candidates:
                            break

                        if random.random() < q0:
                            next_node = max(candidates, key=lambda x: x[1])[0]
                        else:
                            total = sum(w for _, w in candidates)
                            r = random.uniform(0, total)
                            acc = 0.0
                            for rid, d in candidates:
                                acc += d
                                if acc >= r:
                                    next_node = rid
                                    break

                        ant_tours[vehicle].append(next_node)
                        visited.add(next_node)
                        caps[vehicle] -= self.problem.requests[next_node].demand

                total_distance = sum(
                    self.problem.distance(i, j)
                    for tour in ant_tours.values()
                    for i, j in zip(tour[:-1], tour[1:])
                )

                if total_distance < best_distance:
                    best_distance = total_distance
                    best_tour = ant_tours

            for v, tour in best_tour.items():
                for i, j in zip(tour[:-1], tour[1:]):
                    tau[i][j] = (1 - rho) * tau[i][j] + rho * (1.0 / best_distance)

        return best_tour

    def _metric(self, i, j, rs):
        bi = rs[i] if i != 0 else 0
        ti = self.problem.requests[i].service_time if i != 0 else 0
        sj = self.problem.requests[j].time_window_start
        fj = self.problem.requests[j].time_window_end
        dij = self.problem.distance(i, j)
        tmp = bi + ti + dij
        bj = max(sj, tmp)
        rs[j] = bj
        Tij = bj - (bi + ti)
        uij = fj - tmp
        return 0.4 * dij + 0.4 * Tij + 0.2 * uij

    def _is_feasible(self, i, j, cap, rs):
        start = rs[i] if i != 0 else 0
        service = self.problem.requests[i].service_time if i != 0 else 0
        arrival = start + service + self.problem.distance(i, j)
        return arrival <= self.problem.requests[j].time_window_end and cap >= self.problem.requests[j].demand





