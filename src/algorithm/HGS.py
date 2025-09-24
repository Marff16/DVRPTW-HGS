import copy
import random
import math
import pandas as pd
import os


from pyvrp.search import _search
from numpy.f2py.crackfortran import beginpattern
from pyvrp._pyvrp import ProblemData, RandomNumberGenerator, Solution, Route
from src.problem.vehicle import Status
from pyvrp.Population import Population
from pyvrp.PenaltyManager import PenaltyManager
from pyvrp.search import LocalSearch, compute_neighbours
from pyvrp.solve import SolveParams
from pyvrp.diversity import broken_pairs_distance as bpd
from pyvrp.crossover import selective_route_exchange as srex, ordered_crossover as ox
from pyvrp.stop import MaxRuntime, MaxIterations
from src.helper.GeneticAlgorithmAdapted import GeneticAlgorithmAdapted
from src.algorithm.PyVRP import PyVRP
from dataclasses import dataclass

@dataclass
class Delay:
    current_node: int
    next_node: int
    at_time: int
    duration: int

def _to_problem_data(problem):
    """
    Converts a user-defined problem to PyVRP's internal ProblemData format.

    @param problem Custom problem object
    @return ProblemData instance
    """
    return PyVRP(problem).model.data()

def _split_time_interval(N, m):
    """
    Splits a total time horizon into m roughly equal-sized intervals.

    @param N Total time horizon
    @param m Number of intervals
    @return List of (start, end) tuples
    """
    base = N // m
    remainder = N % m
    intervals, start = [], 0
    for i in range(m):
        length = base + 1 if i < remainder else base
        intervals.append((start, start + length))
        start += length
    return intervals

def apply_committed_prefixes(routes: list[list[int]], commits: dict[int, list[int]]) -> list[list[int]]:
    """
    Prepends committed prefixes to given route list in-place.

    @param routes Current route solution
    @param commits Dictionary of {vehicle_idx: committed_request_ids}
    @return Updated routes with commits applied
    """
    return [commits.get(i, []) + [c for c in route if c not in commits.get(i, [])]
            for i, route in enumerate(routes)]

class HGS:
    """
    Hybrid Genetic Search (HGS) with time slicing and partial route freezing for dynamic VRP.
    Maintains evolutionary memory across time slices while committing subroutes.
    """

    def __init__(self, problem, seed=None, p_a=0.25, stopping_criterion=1, amount_slices=20, t_cpu_time=2, iterations=1000, time_threshold=1.0, capacity_threshold=1.0, log_exp1=False, init_commits=None, log_exp2=False, log_exp3=False):
        """
        Initializes the HGS algorithm with problem data and solver configuration.

        @param problem Custom problem instance
        @param seed Random seed for reproducibility
        @param t_working_day CPU budget in arbitrary time units
        @param amount_slices Number of time slices to divide planning horizon
        @param t_cpu_time CPU time in seconds: how much time we got to optimize at each new time slice
        """
        self.problem = problem
        self.seed = seed
        self.problem_data = _to_problem_data(problem)
        self.rng = RandomNumberGenerator(seed=seed)
        self.params = SolveParams()
        self.neighbours = compute_neighbours(self.problem_data, self.params.neighbourhood)

        self.p_a = p_a
        self.p_na = 1 - p_a

        # 0 - use Iterations, 1 - use time
        self.stopping_criterion = MaxIterations(iterations) if stopping_criterion == 0 else MaxRuntime(t_cpu_time)

        self.ls = LocalSearch(self.problem_data, self.rng, self.neighbours)
        for op in self.params.node_ops:
            self.ls.add_node_operator(op(self.problem_data))
        for op in self.params.route_ops:
            self.ls.add_route_operator(op(self.problem_data))

        self.pm = PenaltyManager.init_from(self.problem_data, self.params.penalty)
        self.cost_eval = self.pm.cost_evaluator()
        self.pop = Population(bpd, self.params.population)

        self.crossover = srex if self.problem_data.num_vehicles > 1 else ox
        self.max_time = problem.max_time
        self.amount_slices = amount_slices
        self.time_slices = _split_time_interval(self.max_time, amount_slices)
        self.slice_cpu_time = t_cpu_time

        self.initial_capacity = problem.vehicles[0].capacity

        # self.projected_arrival_times[0]: the time at which we left the previous request to get to the current one
        # self.projected_arrival_times[1]: The second is the arrival time at which we arrive at the current node
        # self.projected_arrival_times[2]: The deployment time -> when we leave the current node again (this can be delayed)
        self.projected_arrival_times = {req_id: (float("inf"),0) for req_id in problem.requests}
        self.projected_arrival_times.update({0: (float(self.problem.max_time - 1), 0)})

        self.committed_requests = set()

        self.vehicle_commits_org = {
            vidx: {"type": 0, "commits": []}
            for vidx, veh in self.problem.vehicles.items()
        }
        self.vehicle_commits_pyvrp = {
            vidx: {"type": 0, "commits": []}
            for vidx, veh in self.problem.vehicles.items()
        }

        self.vehicle_done_requests = {vid: [0] for vid in self.problem.vehicles}

        # Two threshold for delaying travel within routes -> we want to delay there start into the next time slice if we operate within the allowed thresholds
        # time_threshold is a factor
        self.time_threshold = time_threshold #
        self.capacity_threshold = capacity_threshold # > if remaining capacity greater than capacity_threshold  of the initial than allow delaying

        # Vehicle -> Liste von Delay-Objekten
        self.delays = {vid: [] for vid in self.problem.vehicles}

        self.prints = False

        self.request_storage = []
        self.current_solution = None
        self.current_time_slice_idx = 0
        self.current_time_slice = self.time_slices[0]

        # Flags
        self.log_exp1 = log_exp1
        self.log_exp2 = log_exp2
        self.log_exp3 = log_exp3
        self.init_commits = init_commits if init_commits is not None else {}

        self.stopping_criterion = MaxIterations(iterations) if self.log_exp1 or self.log_exp2 else MaxRuntime(t_cpu_time)
        if self.prints:
            print(f"\nUsing stopping criterion MaxIterations of {iterations}\n") if self.log_exp1 or self.log_exp2 else print(f"\nUsing stopping criterion MaxRuntime of {t_cpu_time} seconds\n")

        # Logger
        self.solution_log_exp1 = []
        self.solution_log_exp2 = []
        self.solution_log_exp3 = []

    def get_action(self, obs):
        """
        Main decision loop. Called at each simulation step with current observation.

        @param obs Dictionary containing keys: "problem", "new_requests", "current_time"
        @return Dictionary of vehicle_id -> action (currently None)
        """
        problem, new_requests, current_time = self.get_relevant_info(obs)
        self.problem.requests = dict(sorted(self.problem.requests.items()))
        self.request_storage.extend(new_requests.items())

        if current_time == 0:

            if self.init_commits != {}:
                # This is only for exp1 -> init_commits will be {} in any other case
                self.create_complete_commits()
                init = self.generate_new_solutions()
                self.ls._ls.set_committed_prefixes(self.make_prefixes(self.init_commits))

            else:
                init = [Solution.make_random(self.problem_data, self.rng)
                        for _ in range(self.params.population.min_pop_size)]

            self.solver = GeneticAlgorithmAdapted(
                self.problem_data, self.pm, self.rng, self.pop, self.ls, self.crossover,
                init, self.params.genetic, track_iterations=self.log_exp1, problem=self.problem, committed_prefixes=self.init_commits)

            self.update_mappings(convert_ids=False)
            self.current_solution = self.solver.run(stop=copy.deepcopy(self.stopping_criterion), init=True)
            if self.log_exp1:
                self.store_iteration_info()

            self.store_routes(self.current_solution.best)

            self.update_projected_starting_times_all_routes(init=True)
            self.request_storage.clear()

        if current_time >= self.current_time_slice[1]:
            self.update_time_slice()
            self.commit_nodes()

            if self.request_storage:
                # Update all Genetic Algorithm Attributes based on the new requests (population, neighbours and so on)
                self.rebuild_with_updated_problem_data()

                # Within this function we also update the mappings of ids
                new_solutions = self.generate_new_solutions()

                # Update the mapping before generating the new solutions - only if the above method is commented
                # self.update_mappings(convert_ids=True)
                # new_solutions = [Solution.make_random(self.problem_data, self.rng)
                #         for _ in range(self.params.population.min_pop_size)]

                self.ls._ls.set_committed_prefixes(self.make_prefixes(self.vehicle_commits_pyvrp))
                self.solver = GeneticAlgorithmAdapted(
                    self.problem_data, self.pm, self.rng, self.pop, self.ls, self.crossover,
                    new_solutions, self.params.genetic, track_iterations=self.log_exp1, problem=self.problem, committed_prefixes=self.vehicle_commits_pyvrp)

                self.current_solution = self.solver.run(stop=copy.deepcopy(self.stopping_criterion), init=True)
                self.adapt_routes(self.current_solution.best)

                self.update_projected_starting_times_all_routes()
                self.request_storage.clear()
            else:
                if self.prints:
                    print(f"[INFO] No new requests available between {self.current_time_slice[0]} and {self.current_time_slice[1]}.")
        # Get the actions
        vehicle_actions = self.extract_vehicle_actions(current_time)
        return vehicle_actions

    def extract_vehicle_actions(self, current_time):
        """
        Extracts the first unfinished request (action) for each vehicle that is currently IDLE.

        For each vehicle, this method cuts its current route at the first node
        that is not present in vehicle_done_requests, and returns the first unfinished request.
        For vehicles that are not IDLE, None is returned.

        @return dict: Mapping from vehicle index to the first unfinished request (node ID), or None.
        """

        def cut_route_at_first_uncommon(current_route, done_requests):
            """
            Cuts the current_route at the first node not in done_requests.
            Returns the first unfinished node, or None if all nodes are done.
            """
            done_set = set(done_requests)
            for node in current_route:
                if node not in done_set:
                    return node
            return None

        vehicle_actions = {vidx: {"next_action": None, "projected_times": None} for vidx in self.problem.vehicles}
        for vidx, route in self.current_routes.items():
            vehicle = self.problem.vehicles[vidx]
            if vehicle.current_status == Status.IDLE:
                next_action = cut_route_at_first_uncommon(route, self.vehicle_done_requests[vidx])
                if next_action is None and route == self.vehicle_done_requests[vidx][1:]:
                    next_action = 0

                solution_tightness = self.calculate_tightness(self.current_routes)
                solution_tightness_of_vidx = solution_tightness[vidx]

                if next_action != 0:
                    relevant_tightness = solution_tightness_of_vidx[
                                         [t[0] for t in solution_tightness_of_vidx].index(next_action):
                                         ]
                    min_tightness = min(relevant_tightness, key=lambda x: x[1])

                    used_capacity = sum(self.problem.requests[item[0]].demand for item in solution_tightness_of_vidx)
                    remaining_capacity = self.initial_capacity - used_capacity
                    capacity_ratio = remaining_capacity / self.initial_capacity

                    route_time = self.get_route_time(route)
                    time_ratio = min_tightness[1]/route_time

                    # thresholds
                    time_threshold_value = self.time_threshold
                    capacity_threshold = self.capacity_threshold

                    delaying = True
                    if capacity_ratio >= capacity_threshold and time_ratio >= time_threshold_value:
                        time_diff = self.current_time_slice[1] - current_time
                        if time_diff > min_tightness[1]:
                            if self.prints:
                                print("[INFO] We are not delaying due to immediate time_window violations although we didn't violate the thresholds")
                        else:
                            if vehicle.current_customer is None:
                                # We are at the depot
                                current_location = 0
                            else:
                                current_location = vehicle.current_customer.id

                            if self.delays[vidx] and self.delays[vidx][-1].at_time < self.current_time_slice[1]:
                                if self.prints:
                                    print(f"[INFO] We have delayed node {current_location} at {self.delays[vidx][-1].at_time} before -> Not twice in a single time slice")
                            else:
                                self.delays[vidx].append(Delay(current_node=current_location, next_node=next_action, at_time=current_time, duration=time_diff))
                                if self.prints:
                                    print(f"[INFO] Vehicle {vidx}: delaying start from {vehicle.current_customer.id} at t={current_time} by {time_diff}")
                                self.update_projected_starting_times_one_route(vehicle, route, current_location, next_action, time_diff)
                    else:
                        # --- DIMACS integerisierte Startzeit ---
                        current_starting_time = math.ceil(self.projected_arrival_times[next_action][0]/10)
                        if current_starting_time == 0:
                            done_requests = self.vehicle_done_requests[vidx]
                            vehicle_actions[vidx] = {
                                "next_action": next_action,
                                "projected_times": tuple(v for v in self.projected_arrival_times[next_action]),
                            }
                            delaying = False
                            done_requests.append(next_action)
                        else:
                            if current_starting_time == current_time:
                                done_requests = self.vehicle_done_requests[vidx]
                                vehicle_actions[vidx] = {
                                    "next_action": next_action,
                                    "projected_times": tuple(v for v in self.projected_arrival_times[next_action]),
                                }
                                delaying = False
                                done_requests.append(next_action)
                else:
                    # In this case we return to the Depot
                    done_requests = self.vehicle_done_requests[vidx]
                    vehicle_actions[vidx] = {
                        "next_action": next_action,
                        "projected_times": (current_time*10, float("inf"), float("inf")),
                    }
                    delaying = False
                    done_requests.append(next_action)

                if next_action is not None and not delaying:
                    request = self.problem.requests[next_action] if next_action != 0 else self.problem.depot
                    request.is_committed = True
                    if request.id not in self.vehicle_commits_org[vidx]["commits"]:
                        self.vehicle_commits_pyvrp[vidx]["commits"].append(self.request_id_to_internal[next_action])
                        self.vehicle_commits_org[vidx]["commits"].append(next_action)

        return vehicle_actions

    def calculate_tightness(self, routes):
        solution_tightness = {route_id: ([],0) for route_id in routes.keys()}
        data = self.problem

        for route_id, route in routes.items():
            route_tightness = []
            for req_id in route:
                arrival_time = self.projected_arrival_times[req_id][1] / 10
                route_tightness.append((req_id, round(data.requests[req_id].time_window_end - arrival_time,1)))
            solution_tightness[route_id] = route_tightness
        return solution_tightness

    def get_num_top_solutions(self):
        """
        Returns the number of top solutions to consider.
        If there are fewer than MIN_ELITES feasible solutions, returns that number instead.
        Otherwise, applies the elite fraction and min/max bounds.
        """
        ELITE_FRAC = 0.25  # take ~25% of feasible
        MIN_ELITES = 3  # but never take fewer than 3 (if available)
        MAX_ELITES = 15  # and never take more than 15

        n = self.pop.num_feasible()
        if n < MIN_ELITES:
            return n  # If there are fewer than MIN_ELITES, return actual count

        num_top_feasible = max(MIN_ELITES, min(MAX_ELITES, math.ceil(n * ELITE_FRAC)))
        return num_top_feasible

    def store_routes(self, solution: Solution):
        """
        Converts internal PyVRP request IDs to original request IDs and stores converted routes.

        @param solution A Solution object returned from PyVRP
        """
        routes = solution.routes()
        self.current_routes = {}

        vehicle_keys = list(self.vehicle_commits_org.keys())

        for i, route in enumerate(routes):
            if i < len(vehicle_keys):
                vidx = vehicle_keys[i]
                converted = [self.internal_to_request_id[request] for request in route]
                self.current_routes[vidx] = converted

    def remap_routes(self, solution_routes: dict[int, list[int]]) -> dict[int, list[int]]:
        """
        Remaps the vehicle IDs in solution_routes to match those in self.vehicle_commits_org.
        Strategy:
          - For each committed prefix in self.vehicle_commits_org:
              * If prefix is non-empty: find the route in solution_routes starting with it.
              * Copy that route to the correct vehicle index.
          - Skip empty prefixes for now.
          - Afterwards: fill remaining vehicle slots with leftover routes.
          - Finally: return dictionary sorted by vehicle IDs.
        """
        solution_routes_copy = solution_routes.copy()
        remapped_routes: dict[int, list[int]] = {}
        used_new_ids = set()

        # 1. Handle committed prefixes
        for vid_org, info in self.vehicle_commits_org.items():
            prefix = info["commits"]
            if not prefix:
                continue

            found_id = None
            for vid_new, new_route in solution_routes_copy.items():
                if vid_new in used_new_ids:
                    continue
                if len(new_route) >= len(prefix) and all(
                        new_route[i] == prefix[i] for i in range(len(prefix))
                ):
                    found_id = vid_new
                    break

            if found_id is not None:
                remapped_routes[vid_org] = solution_routes_copy[found_id]
                used_new_ids.add(found_id)
            else:
                remapped_routes[vid_org] = []  # fallback if prefix not found

        # 2. Fill empty prefix slots with leftover routes
        leftover_routes = [
            route for vid, route in solution_routes_copy.items() if vid not in used_new_ids
        ]

        for vid_org, prefix in self.vehicle_commits_org.items():
            if vid_org not in remapped_routes:
                if leftover_routes:
                    remapped_routes[vid_org] = leftover_routes.pop(0)
                else:
                    remapped_routes[vid_org] = []

        # 3. Sort by vehicle ID
        remapped_routes = dict(sorted(remapped_routes.items(), key=lambda x: x[0]))

        return remapped_routes

    def adapt_routes(self, solution: Solution):
        """
        Adapts the self.current_routes attribute using the new solution but keeping
        the committed nodes in order.

        Empty routes are skipped (they will not be added to self.current_routes).
        """
        solution_routes = self.pyvrp_solution_to_org_routes(solution)
        solution_routes_remap = self.remap_routes(solution_routes)

        # Clear previous entries completely
        self.current_routes = {}

        for vidx, new_route in solution_routes_remap.items():
            if not new_route:  # leere Routen überspringen
                continue

            if new_route[:len(self.vehicle_commits_org[vidx]["commits"])] == self.vehicle_commits_org[vidx]["commits"]:
                self.current_routes[vidx] = new_route
            else:
                raise ValueError(
                    f"[WARNING]: There is a mismatch in the solution: "
                    f"{new_route} violates the commit condition!"
                )

    def update_projected_starting_times_all_routes(self, init=False):
        """
        Estimates projected service start times for each request,
        including accumulated delays stored in self.delays.
        """
        data = self.problem

        node_delays: dict[int, int] = {}
        for delays in self.delays.values():
            for d in delays:
                if d.current_node == 0:  # never delay depot -> this is automatically taken care of because no commit is being made
                    continue
                node_delays[d.current_node] = node_delays.get(d.current_node, 0) + d.duration

        commits_list = [req for v in self.vehicle_commits_org.values() for req in v["commits"]]
        for route in self.current_routes.values():
            if not route:
                continue

            first_request = route[0]
            if init:
                time = 0
            elif first_request in commits_list:
                time = self.projected_arrival_times[first_request][0]
            else:
                time = self.current_time_slice[0] * 10

            prev = data.depot.id
            for request in route:
                beginning_time = time
                travel = int(math.floor(data.distance_matrix[prev][request] * 10))
                time += travel
                arrival_time = time

                tw_start = data.requests[request].time_window_start
                tw_end = data.requests[request].time_window_end
                service_time = data.requests[request].service_time
                time = max(time, tw_start*10)

                if time > tw_end*10:
                    raise RuntimeError(
                        f"[ERROR]: Tried to arrive at request {request} at {time} although fi is {tw_end}."
                    )

                extra_delay = node_delays.get(request, 0)
                time += service_time * 10 + extra_delay * 10

                deployment_time = time
                self.projected_arrival_times[request] = (
                    beginning_time,
                    arrival_time,
                    deployment_time,
                )
                prev = request

    def update_projected_starting_times_one_route(self, vehicle, route, current_location, next_node, delay=0):
        """
        Estimates projected service start times for all requests in one route,
        using DIMACS scaling (×10 for all times).
        """
        data = self.problem
        after_delay = False
        prev = 0

        if current_location == 0:
            current_start_time = self.projected_arrival_times[next_node][0]
            time = current_start_time + delay*10

            beginning_time = int(math.floor(time))
            vehicle.ready_time = int(beginning_time / 10)
            time += int(math.floor(data.distance_matrix[0][next_node]*10))
            arrival_time = time
            arrival_time = int(math.floor(max(arrival_time, data.requests[next_node].time_window_start*10)))
            time = arrival_time + data.requests[next_node].service_time * 10
            deployment_time = time
            # Also adapt projected times for next_node
            self.projected_arrival_times[next_node] = (beginning_time, arrival_time, deployment_time)

            after_delay = True

        for request in route:
            if request == current_location:
                # Get the current time we are leaving
                time = self.projected_arrival_times[request][2]
                # delay wird hier auf DIMACS-Skala gebracht
                scaled_delay = delay * 10

                # Increase the time
                time += scaled_delay

                # Get distance between the two nodes
                distance = data.distance_matrix[current_location][next_node] * 10

                beginning_time = int(math.floor(time))
                arrival_time = int(math.floor(time + distance))
                time = max(arrival_time, data.requests[next_node].time_window_start*10)

                if time > data.requests[next_node].time_window_end*10:
                    raise RuntimeError(
                        f"Tried to delay request {current_location} while travelling to {next_node} by {int(time/10)} although fi is {data.requests[request].time_window_end}."
                    )

                time += int(math.floor(data.requests[next_node].service_time * 10))
                deployment_time = time
                new_tuple_for_current_location = (self.projected_arrival_times[current_location][0], self.projected_arrival_times[current_location][1], beginning_time)
                self.projected_arrival_times[current_location] = new_tuple_for_current_location
                self.projected_arrival_times[next_node] = (beginning_time, arrival_time, deployment_time)
                prev = request
                after_delay = True
                continue
            else:
                if after_delay and request != next_node:
                    beginning_time = time
                    time += int(math.floor(data.distance_matrix[prev][request] * 10))
                    arrival_time = time

                    tw_start = data.requests[request].time_window_start * 10

                    time = max(time, tw_start)

                    if time > data.requests[request].time_window_end*10:
                        raise RuntimeError(
                            f"[ERROR]: Tried to delay request {request} to {int(time/10)} although fi is {data.requests[request].time_window_end}."
                        )

                    time += int(math.floor(data.requests[request].service_time * 10))
                    deployment_time = time
                    self.projected_arrival_times[request] = (beginning_time, arrival_time, deployment_time)
                    prev = request
                else:
                    prev = request
                continue

    def commit_nodes(self):
        """
        Commits nodes with projected start times within the current time slice.
        Updates vehicle_commits with fixed prefixes.
        """
        slice_end = self.current_time_slice[1]

        # 1. Markiere Requests als committed
        for req_id, arrival_time in self.projected_arrival_times.items():
            time_window_start = (
                self.problem.requests[req_id].time_window_start if req_id != 0
                else self.problem.depot.time_window_start
            )
            request = self.problem.requests[req_id] if req_id != 0 else self.problem.depot

            if max(arrival_time[1], time_window_start) <= slice_end or request.is_committed:
                request.is_committed = True
                self.committed_requests.add(req_id)

        # 2. Entferne committed Requests aus request_storage
        self.request_storage = [
            (req_id, req) for req_id, req in self.request_storage
            if req_id not in self.committed_requests
        ]

        # 3. Aktualisiere committed Prefixes (immer längstmögliches Präfix beibehalten)
        for vidx, route in self.current_routes.items():
            committed = []
            for req_id in route:
                if req_id in self.committed_requests:
                    committed.append(req_id)
                else:
                    break

            self.vehicle_commits_pyvrp[vidx]["commits"] = [self.request_id_to_internal[req_id] for req_id in committed]
            self.vehicle_commits_org[vidx]["commits"] = committed

    def update_time_slice(self):
        """
        Advances to the next time slice.
        """
        self.current_time_slice_idx += 1
        if self.current_time_slice_idx < len(self.time_slices):
            self.current_time_slice = self.time_slices[self.current_time_slice_idx]

    def get_relevant_info(self, obs):
        """
        Extracts the current problem, new requests, and time from the observation.

        @param obs Observation dictionary
        @return Tuple (problem, new_requests, current_time)
        """
        return obs["problem"], obs["new_requests"], obs["current_time"]

    def rebuild_with_updated_problem_data(self):

        for vidx, veh in self.problem.vehicles.items():
            if self.vehicle_commits_org[vidx]["commits"] == []:  # alle Fahrzeuge, die noch nicht aktiv sind
                veh.ready_time = self.current_time_slice[0]

        # 1. Arbeitskopie für dieses Rebuild
        self.problem_working = copy.deepcopy(self.problem)

        # 2. Delays in Arbeitskopie einarbeiten
        for vidx, delays in self.delays.items():
            for d in delays:
                if d.current_node == 0:  # never delay depot -> this is automatically taken care of because no commit is being made
                    continue
                if d.current_node in self.problem_working.requests:
                    self.problem_working.requests[d.current_node].service_time += d.duration

        # 4. Aus Arbeitskopie die PyVRP-Daten ableiten
        self.problem_data = _to_problem_data(self.problem_working)
        self.rng = RandomNumberGenerator(seed=self.seed)
        self.params = SolveParams()
        self.neighbours = compute_neighbours(self.problem_data, self.params.neighbourhood)

        self.ls = LocalSearch(self.problem_data, self.rng, self.neighbours)
        for op in self.params.node_ops:
            self.ls.add_node_operator(op(self.problem_data))
        for op in self.params.route_ops:
            self.ls.add_route_operator(op(self.problem_data))

        self.pm = PenaltyManager.init_from(self.problem_data, self.params.penalty)
        self.cost_eval = self.pm.cost_evaluator()
        self.pop = Population(bpd, self.params.population)

        self.crossover = srex if self.problem_data.num_vehicles > 1 else ox

        # --- NEU: Mapping ready_time → vehicle_type ---
        sorted_vehicles = sorted(
            self.problem.vehicles.items(), key=lambda kv: kv[1].ready_time
        )

        current_type = -1
        last_ready = None
        for vidx, veh in sorted_vehicles:
            if last_ready is None or veh.ready_time != last_ready:
                current_type += 1
                last_ready = veh.ready_time

            # Update type in both commit dicts
            self.vehicle_commits_org[vidx]["type"] = current_type
            self.vehicle_commits_pyvrp[vidx]["type"] = current_type

    def build_solution_with_ready_times(self, base_routes: list[list[int]]) -> Solution:
        """
        Baut eine PyVRP-Solution aus base_routes, wobei VehicleTypes über
        den type in Commits zugeordnet werden (Mapping aus rebuild_with_updated_problem_data).
        """
        routes_cpp = []
        for vidx, visits in enumerate(base_routes):
            if not visits:
                continue

            veh_type = self.vehicle_commits_pyvrp[vidx]["type"]

            if veh_type >= self.problem_data.num_vehicle_types:
                raise RuntimeError(
                    f"veh_type={veh_type} not valid, "
                    f"num_vehicle_types={self.problem_data.num_vehicle_types}"
                )

            routes_cpp.append(Route(self.problem_data, visits, veh_type))

        return Solution(self.problem_data, routes_cpp)

    def generate_new_solutions(self) -> list[Solution]:
        """
        Generates new solution candidates:
          - Start with committed prefixes per vehicle.
          - Distribute remaining requests with a bias:
            * 80%: append to a non-empty route (uniform among non-empty).
            * 20%: append to the first currently empty route (by index).
              - If the chosen kind of route doesn't exist at that moment, fall back to the other kind.

        @return List of new Solution instances
        """
        # Ensure mappings are up-to-date
        self.update_mappings(convert_ids=True)

        total_needed = self.params.population.min_pop_size
        random_solutions: list[Solution] = []

        # Deterministic RNG across the whole generation loop
        python_rng = random.Random(self.seed)

        num_vehicles = self.problem_data.num_vehicles
        all_requests = set(range(1, self.problem_data.num_clients + 1))

        while len(random_solutions) < total_needed:
            try:
                # --- 1) Build new routes list based on committed prefixes ---
                base_routes: list[list[int]] = [[] for _ in range(num_vehicles)]

                if self.vehicle_commits_pyvrp:
                    for vidx, info in self.vehicle_commits_pyvrp.items():
                        prefix = info["commits"]
                        if 0 <= vidx < num_vehicles and prefix:
                            base_routes[vidx] = list(prefix)

                # --- 2) Determine unassigned requests ---
                committed: set[int] = set()
                if self.vehicle_commits_pyvrp:
                    for info in self.vehicle_commits_pyvrp.values():
                        committed.update(info["commits"])

                unassigned_requests = list(all_requests - committed)

                python_rng.shuffle(unassigned_requests)  # deterministic

                # --- 3) Track active and empty routes incrementally ---
                active_idxs = [i for i, r in enumerate(base_routes) if r]
                empty_idxs = [i for i, r in enumerate(base_routes) if not r]

                # --- 4) Assign each request randomly with 80/20 bias ---
                for request in unassigned_requests:
                    roll = python_rng.random()
                    chosen_vehicle = None

                    if roll < self.p_a:
                        # Prefer an active route
                        if active_idxs:
                            chosen_vehicle = python_rng.choice(active_idxs)
                        elif empty_idxs:
                            chosen_vehicle = empty_idxs[0]  # fallback to first empty
                    else:
                        # Prefer the first empty route
                        if empty_idxs:
                            chosen_vehicle = empty_idxs[0]
                        elif active_idxs:
                            chosen_vehicle = python_rng.choice(active_idxs)  # fallback

                    # Final safety guard (should not normally happen)
                    if chosen_vehicle is None:
                        chosen_vehicle = python_rng.randrange(num_vehicles)
                        raise RuntimeError("Chosen vehicle should never be None")

                    was_empty = (len(base_routes[chosen_vehicle]) == 0)
                    base_routes[chosen_vehicle].append(request)

                    # If this was the first assignment to an empty route,
                    # move it from empty to active
                    if was_empty:
                        if empty_idxs and empty_idxs[0] == chosen_vehicle:
                            empty_idxs.pop(0)
                        else:
                            # Defensive remove in case of fallback
                            try:
                                empty_idxs.remove(chosen_vehicle)
                            except ValueError:
                                pass
                        active_idxs.append(chosen_vehicle)

                # --- 5) Build the solution and add it to the pool ---
                non_empty_routes = [route for route in base_routes if route]

                # Guard against duplicate clients
                seen = set()
                for r in non_empty_routes:
                    for c in r:
                        if c in seen:
                            raise RuntimeError(f"Duplicate client {c} detected before building Solution")
                        seen.add(c)

                solution = self.build_solution_with_ready_times(base_routes)
                random_solutions.append(solution)


            except RuntimeError as e:
                # Print the error for debugging, then retry
                if self.prints:
                    print(f"[generate_new_solutions] RuntimeError: {e}")
                continue

        return random_solutions

    def add_new_requests(self, routes, new_requests: list[int]) -> Solution:
        # Calculate the average distance of the new requests to the route and then insert
        routes_tmp = copy.deepcopy(routes)
        for request_id in new_requests:
            avg_dists = []
            for route_id, route in enumerate(routes_tmp):
                # get route requests
                route_requests = [j for j in route]

                # Calculate average distance
                distances = [self.problem.distance_matrix[request_id][j_id] for j_id in route_requests]
                avg_dist_route = sum(distances) / len(distances) if distances else float('inf')
                avg_dists.append(avg_dist_route)

            # Find the route index with the minimum average distance
            min_idx = avg_dists.index(min(avg_dists))

            rng = random.Random(self.seed)  # Create reproducible RNG
            idx = rng.randint(len(self.vehicle_commits_pyvrp[min_idx]), len(routes_tmp[min_idx]))  # Pick random insert position (keeping the commits in mind)
            routes_tmp[min_idx].insert(idx, request_id)

        return routes_tmp

    def update_mappings(self, convert_ids: bool = False):
        """
        Rebuilds the internal<->external ID mappings from scratch
        using all current requests in self.problem.requests.

        @param convert_ids whether or not we have to convert the vehicle commits -> if this is the first update_mappings
        we don't have those yes so it should be false
        """

        self.request_id_to_internal = {0:0}
        self.internal_to_request_id = {0:0}

        # Use enumerate to assign contiguous internal IDs (0, 1, 2, ...)
        for internal_id, req_id in enumerate(self.problem.requests.keys()):

            self.request_id_to_internal[req_id] = internal_id+1
            self.internal_to_request_id[internal_id+1] = req_id

        if convert_ids:
            self.vehicle_commits_pyvrp = {
                vidx: {
                    "type": info["type"],
                    "commits": [self.request_id_to_internal[req_id] for req_id in info["commits"]]
                }
                for vidx, info in self.vehicle_commits_org.items()
            }

    def org_routes_to_pyvrp_solution(self, routes: dict) -> Solution:
        """Converts original routes dict to PyVRP Solution."""
        vehicle_indices = list(self.vehicle_commits_pyvrp.keys())
        pyvrp_routes = []

        for vehicle_idx in vehicle_indices:
            if vehicle_idx in routes and routes[vehicle_idx]:
                pyvrp_routes.append([self.request_id_to_internal[req] for req in routes[vehicle_idx]])
            else:
                pyvrp_routes.append([])

        # Remove trailing empty routes
        while pyvrp_routes and not pyvrp_routes[-1]:
            pyvrp_routes.pop()

        return Solution(self.problem_data, pyvrp_routes)

    def pyvrp_solution_to_org_routes(self, solution: Solution) -> dict:
        """Converts PyVRP solution to original routes, matching by committed prefixes."""
        pyvrp_routes = solution.routes()
        org_routes = {}
        used_routes = set()

        # Match routes to vehicles by committed prefixes
        for vehicle_idx, info in self.vehicle_commits_pyvrp.items():
            committed_pyvrp = info["commits"]
            if not committed_pyvrp:
                continue
            for route_idx, route in enumerate(pyvrp_routes):
                if route_idx not in used_routes:
                    route_list = list(route)  # Convert Route object to list
                    if route_list[:len(committed_pyvrp)] == committed_pyvrp:
                        org_routes[vehicle_idx] = [self.internal_to_request_id[req] for req in route_list]
                        used_routes.add(route_idx)
                        break

        # Assign remaining routes to vehicles without commits
        remaining_routes = [i for i in range(len(pyvrp_routes)) if i not in used_routes]
        vehicles_no_commits = [v for v, info in self.vehicle_commits_pyvrp.items() if not info["commits"]]

        for i, route_idx in enumerate(remaining_routes):
            if i < len(vehicles_no_commits):
                vehicle_idx = vehicles_no_commits[i]
                route_list = list(pyvrp_routes[route_idx])  # Convert Route object to list
                org_routes[vehicle_idx] = [self.internal_to_request_id[req] for req in route_list]

        return org_routes

    def get_solution_cost(self, sol: Solution) -> float:
        """
        Calculates the total cost of a solution

        @param a solution object with pyvrp ids
        """
        depot_id = 0  # user requirement

        # Internal (PyVRP) -> external (problem request) ID mapping.
        # Assumes `self.problem.requests` is already in deterministic order.
        request_ids = list(self.problem.requests.keys())

        dm = self.problem.distance_matrix

        def dist(a: int, b: int) -> float:
            return dm[a][b]


        total = 0.0
        for route in sol.routes():
            prev = depot_id
            # visit each internal request in the PyVRP Route
            for internal_request in route:
                req_id = self.internal_to_request_id[internal_request]
                total += dist(prev, req_id)
                prev = req_id
            # return to depot
            total += dist(prev, depot_id)

        return total

    def print_routes_with_original_ids(self, routes):
        new_routes = []
        for route in routes:
            new_route = []
            for request in route:
                new_route.append(self.internal_to_request_id[request])
            new_routes.append(new_route)

        for idx, route in enumerate(new_routes, start=1):
            if self.prints:
                print(f"Route {idx}: {route}")

    def get_routes_with_original_ids(self, routes):
        new_routes = []
        for route in routes:
            new_route = []
            for request in route:
                new_route.append(self.internal_to_request_id[request])
            new_routes.append(new_route)

        return new_routes

    def get_routes_with_pyvrp_ids(self, routes):
        new_routes = []
        for route in routes:
            new_route = []
            for request in route:
                new_route.append(self.request_id_to_internal[request])
            new_routes.append(new_route)
        return new_routes

    def get_route_cost(self, route):
        if not route:
            return 0
        cost = self.problem.distance_matrix[0][route[0]]
        for i in range(len(route) - 1):
            cost += self.problem.distance_matrix[route[i]][route[i + 1]]
        cost += self.problem.distance_matrix[route[-1]][0]
        return cost

    def get_route_time(self, route):
        last_node_in_route = route[-1]
        departure_time_last_node = self.projected_arrival_times[last_node_in_route][2]/10
        start_time_first_node = self.projected_arrival_times[route[0]][0]/10
        distance_last_node_to_depot = self.problem.distance_matrix[last_node_in_route][0]

        time_travelled = departure_time_last_node + distance_last_node_to_depot - start_time_first_node

        return  time_travelled

    def print_k_best_solutions_in_population(self, k=5):
        """
        Prints the k best (lowest penalised cost) feasible solutions in the population,
        displaying routes with original request IDs and their total cost (using calculate_solution_cost).
        """
        # Collect all feasible solutions, sort by penalised cost
        feasible = [sol for sol in self.pop if sol.is_feasible()]
        feasible.sort(key=lambda sol: self.cost_eval.penalised_cost(sol))

        for idx, sol in enumerate(feasible[:k], start=1):
            if self.prints:
                print(f"\nSolution {idx}:")
            # Convert and print routes with external IDs
            routes = [[self.internal_to_request_id[request] for request in route] for route in sol.routes()]
            for ridx, route in enumerate(routes, start=1):
                if self.prints:
                    print(f"  Route {ridx}: {route}")
            total_cost = self.calculate_solution_cost(sol)
            if self.prints:
                print(f"  Total travel distance: {total_cost:.2f}")
                print(f"  Penalised cost: {self.cost_eval.penalised_cost(sol):.2f}")

    def print_projected_arrivals_vs_tw_end(
            self, *, recompute: bool = False, include_depot: bool = False, precision: int = 2
    ) -> None:
        """
        Pretty-prints, for every vehicle in `self.current_routes`, each node's projected
        arrival time vs. its time-window end, the resulting slack, any delays,
        and at the bottom total travel cost and number of vehicles used.
        """
        if recompute:
            try:
                self.update_projected_starting_times_all_routes()
            except Exception as e:
                print(f"[print_projected_arrivals_vs_tw_end] Warning: could not recompute projections: {e}")

        def tw_start(n: int) -> float:
            return (self.problem.depot.time_window_start if n == 0
                    else self.problem.requests[n].time_window_start)

        def tw_end(n: int) -> float:
            return (self.problem.depot.time_window_end if n == 0
                    else self.problem.requests[n].time_window_end)

        def fmt(x):
            try:
                return f"{round(float(x), precision):.{precision}f}"
            except Exception:
                return str(x)

        total_cost = 0.0
        used_vehicles = 0

        for vidx, route in self.current_routes.items():
            seq = route
            if include_depot:
                seq = [0] + route + [0]

            if route:  # nur echte Routen zählen
                used_vehicles += 1
                total_cost += self.get_route_cost(route)

            print(f"\n[Vehicle {vidx}]")
            print("pos  node  begin    arrive   depart   tw_start  tw_end    slack   delay   status")
            print("---- ----- -------- -------- -------- --------- -------- -------- ------- --------")

            for pos, node in enumerate(seq, start=1):
                begin, arrive, depart = self.projected_arrival_times.get(
                    node, (float("nan"), float("nan"), float("nan"))
                )

                begin /= 10
                arrive /= 10
                depart /= 10

                fi = tw_end(node)
                slack = (fi - arrive) if (isinstance(arrive, (int, float)) and isinstance(fi, (int, float))) else float(
                    "nan")
                status = "LATE" if isinstance(arrive, (int, float)) and arrive > fi else "OK"

                # accumulated delay at this node for this vehicle
                total_delay_here = sum(
                    d.duration for d in self.delays.get(vidx, []) if d.current_node == node
                )

                print(f"{pos:>3}  {node:>4}  {fmt(begin):>8} {fmt(arrive):>8} {fmt(depart):>8} "
                      f"{fmt(tw_start(node)):>9} {fmt(fi):>8} {fmt(slack):>8} {fmt(total_delay_here):>7} {status:>8}")

        # --- Gesamtauswertung ---
        print("\n=== SUMMARY ===")
        print(f"Total travel cost: {round(total_cost, precision)}")
        print(f"Vehicles used:     {used_vehicles}")

    # -------------------------------- FOR EVAL ---------------------------------------------------

    def get_summary(self, solution=None):
        """
        Returns key metrics for a solution (default: current best).
        """
        if solution is None:
            solution = self.current_solution.best

        cost = self.get_solution_cost(solution)
        nv = len(solution.routes())  # number of vehicles
        tardiness = self.compute_tardiness(solution)

        return {
            "cost": cost,
            "nv": nv,
            "tardiness": tardiness,
        }

    def compute_tardiness(self, solution):
        """
        Calculates total tardiness over all requests in solution.
        """
        tardiness = 0
        for route in solution.routes():
            prev = 0
            time = 0
            for internal_id in route:
                req_id = self.internal_to_request_id[internal_id]
                travel = self.problem.distance_matrix[prev][req_id]
                time += travel
                start_tw = self.problem.requests[req_id].time_window_start
                if time < start_tw:
                    time = start_tw
                tardiness += max(0, time - self.problem.requests[req_id].time_window_end)
                time += self.problem.requests[req_id].service_time
                prev = req_id
        return tardiness

    def save_results(self, filepath, results):
        """
        Appends results dictionary to CSV.
        """
        df = pd.DataFrame([results])
        if not os.path.exists(filepath):
            df.to_csv(filepath, index=False)
        else:
            df.to_csv(filepath, mode="a", header=False, index=False)

    def log_routes(self, solution=None):
        """
        Print routes in external IDs.
        """
        if solution is None:
            solution = self.current_solution.best
        for ridx, route in enumerate(solution.routes(), start=1):
            print(f"Route {ridx}: {[self.internal_to_request_id[r] for r in route]}")

    def store_iteration_info(self):
        self.solution_log_exp1.append({
        "iterations_results_costs": getattr(self.solver, "iterations_results_costs", []),
        "iterations_results_vehicles": getattr(self.solver, "iterations_results_vehicles", []),
        "iterations_results_feasible": getattr(self.solver, "iterations_results_feasible", []),
        "iterations_results_diversity": getattr(self.solver, "iterations_results_diversity", []),
        "iterations_results_dist": getattr(self.solver, "iterations_results_dist", []),
    })

    def make_prefixes(self, d: dict[int, dict]) -> dict[int, _search.VehicleCommitInfo]:
        out = {}
        for k, v in d.items():
            info = _search.VehicleCommitInfo()
            info.type = v["type"]
            info.commits = v["commits"]
            out[k] = info
        return out

    def create_complete_commits(self):
        """
        Creates a dict with vehicles starting at 0, all initialised as {"type": 0, "commits": []}.
        Then fills the first free vehicles with the non-empty commits from self.init_commits.
        Finally assigns the structure to vehicle_commits_org and vehicle_commits_pyvrp.
        """
        if not self.init_commits:
            return

        # Sort input commits
        sorted_commits = dict(sorted(self.init_commits.items()))

        # How many vehicles do we have? (max key + 1)
        n_vehicles = max(sorted_commits.keys()) + 1

        # Start with all empty commits
        complete_commits = {
            vidx: {"type": 0, "commits": []} for vidx in range(n_vehicles)
        }

        # Fill the first free slots with actual commits
        insert_idx = 0
        for _, commits in sorted_commits.items():
            if commits:  # only non-empty ones
                # find next free vehicle slot
                while complete_commits[insert_idx]["commits"]:
                    insert_idx += 1
                complete_commits[insert_idx]["commits"] = list(commits)

        # Save
        self.init_commits = complete_commits

        self.vehicle_commits_org = copy.deepcopy(complete_commits)
        self.vehicle_commits_pyvrp = copy.deepcopy(complete_commits)

    def get_sum_all_delays(self) -> int:
        """
        Returns the sum of all delay durations across all vehicles.

        @return int: total delay duration (same unit as stored in Delay.duration)
        """
        total_delay = 0
        for vid, delays in self.delays.items():
            for d in delays:
                total_delay += d.duration
        return total_delay



