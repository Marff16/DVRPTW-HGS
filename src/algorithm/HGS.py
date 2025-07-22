import copy
import random

from pyvrp._pyvrp import ProblemData, RandomNumberGenerator, Solution
from pyvrp.Population import Population
from pyvrp.PenaltyManager import PenaltyManager
from pyvrp.search import LocalSearch, compute_neighbours
from pyvrp.solve import SolveParams
from pyvrp.diversity import broken_pairs_distance as bpd
from pyvrp.crossover import selective_route_exchange as srex, ordered_crossover as ox
from pyvrp.stop import MaxRuntime
from src.helper.GeneticAlgorithmAdapted import GeneticAlgorithmAdapted
from src.algorithm.PyVRP import PyVRP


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
    @param commits Dictionary of {vehicle_idx: committed_client_ids}
    @return Updated routes with commits applied
    """
    return [commits.get(i, []) + [c for c in route if c not in commits.get(i, [])]
            for i, route in enumerate(routes)]

class HGS:
    """
    Hybrid Genetic Search (HGS) with time slicing and partial route freezing for dynamic VRP.
    Maintains evolutionary memory across time slices while committing subroutes.
    """

    def __init__(self, problem, seed=None, t_working_day=100, amount_slices=50):
        """
        Initializes the HGS algorithm with problem data and solver configuration.

        @param problem Custom problem instance
        @param seed Random seed for reproducibility
        @param t_working_day CPU budget in arbitrary time units
        @param amount_slices Number of time slices to divide planning horizon
        """
        self.problem = problem
        self.seed = seed
        self.problem_data = _to_problem_data(problem)
        self.rng = RandomNumberGenerator(seed=seed)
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
        self.max_time = problem.max_time
        self.amount_slices = amount_slices
        self.time_slices = _split_time_interval(self.max_time, amount_slices)
        self.slice_cpu_time = t_working_day / amount_slices

        self.projected_arrival_times = {req_id: float("inf") for req_id in problem.requests}
        self.committed_requests = set()
        self.vehicle_commits = {}

        self.request_storage = []
        self.current_solution = None
        self.current_time_slice_idx = 0
        self.current_time_slice = self.time_slices[0]

    def get_action(self, obs):
        """
        Main decision loop. Called at each simulation step with current observation.

        @param obs Dictionary containing keys: "problem", "new_requests", "current_time"
        @return Dictionary of vehicle_id -> action (currently None)
        """
        problem, new_requests, current_time = self.get_relevant_info(obs)
        self.problem.requests = dict(sorted(self.problem.requests.items()))
        self.request_storage.extend(new_requests.items())
        vehicle_actions = {vid: None for vid in problem.vehicles}

        if current_time == 0:
            init = [Solution.make_random(self.problem_data, self.rng)
                    for _ in range(self.params.population.min_pop_size)]
            for sol in init:
                self.pop.add(sol, self.cost_eval)

            self.solver = GeneticAlgorithmAdapted(
                self.problem_data, self.pm, self.rng, self.pop, self.ls, self.crossover,
                init, self.params.genetic, committed_prefixes={})

            self.current_solution = self.solver.run(stop=MaxRuntime(self.slice_cpu_time), init=True)
            self.convert_solution(self.current_solution.best)
            self.update_projected_starting_times()
            self.request_storage.clear()
            return vehicle_actions

        if current_time >= self.current_time_slice[1]:
            self.update_time_slice()
            self.commit_nodes()

            if self.request_storage:
                # Update all Genetic Algorithm Attributes based on the new requests (population, neighbours and so on)
                self.rebuild_with_updated_problem_data()
                self.update_internal_mappings_with_new_requests()

                # Save the best n Solutions

                top_n_solutions = self.get_top_solutions(5)

                new_clients = [self.request_id_to_internal[req_id] for req_id, _ in self.request_storage]
                self.remove_stale_solutions(new_clients)
                new_solutions = self.generate_new_solutions(new_clients, top_solutions=top_n_solutions)
                for sol in new_solutions:
                    self.pop.add(sol, self.cost_eval)

                while len(self.pop) > self.params.population.max_pop_size:
                    self.pop.remove_worst()

                self.solver = GeneticAlgorithmAdapted(
                    self.problem_data, self.pm, self.rng, self.pop, self.ls, self.crossover,
                    new_solutions, self.params.genetic, committed_prefixes=self.vehicle_commits)

                self.current_solution = self.solver.run(stop=MaxRuntime(self.slice_cpu_time), init=False)
                self.convert_solution(self.current_solution.best)
                self.update_projected_starting_times()
                self.request_storage.clear()

        return vehicle_actions

    def convert_solution(self, solution: Solution):
        """
        Converts internal PyVRP client IDs to original request IDs and stores converted routes.

        @param solution A Solution object returned from PyVRP
        """
        request_ids = list(self.problem.requests.keys())
        self.internal_to_request_id = {
            internal_id + 1: request_id
            for internal_id, request_id in enumerate(request_ids)
        }
        self.request_id_to_internal = {v: k for k, v in self.internal_to_request_id.items()}
        self.converted_routes = []

        for route in solution.routes():
            converted = [self.internal_to_request_id[client] for client in route]
            self.converted_routes.append(converted)

    def update_projected_starting_times(self):
        """
        Estimates projected service start times for each client.
        """
        data = self.problem
        for route in self.converted_routes:
            time = 0
            prev = data.depot.id
            for client in route:
                time += data.distance_matrix[prev][client]
                time = max(time, data.requests[client].time_window_start)
                self.projected_arrival_times[client] = time
                time += data.requests[client].service_time
                prev = client

    def commit_nodes(self):
        """
        Commits nodes with projected start times within the current time slice.
        Updates vehicle_commits with fixed prefixes.
        """
        slice_end = self.current_time_slice[1]
        for req_id, arrival_time in self.projected_arrival_times.items():
            if arrival_time <= slice_end:
                self.committed_requests.add(req_id)

        self.request_storage = [
            (req_id, req)
            for req_id, req in self.request_storage
            if req_id not in self.committed_requests
        ]

        self.vehicle_commits = {}
        for vidx, route in enumerate(self.converted_routes):
            committed = []
            for req_id in route:
                if req_id in self.committed_requests:
                    committed.append(self.request_id_to_internal[req_id])
                else:
                    break
            self.vehicle_commits[vidx] = committed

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
        self.problem_data = _to_problem_data(self.problem)
        self.neighbours = compute_neighbours(self.problem_data, self.params.neighbourhood)

        self.ls = LocalSearch(self.problem_data, self.rng, self.neighbours)
        for op in self.params.node_ops:
            self.ls.add_node_operator(op(self.problem_data))
        for op in self.params.route_ops:
            self.ls.add_route_operator(op(self.problem_data))

        self.pm = PenaltyManager.init_from(self.problem_data, self.params.penalty)
        self.cost_eval = self.pm.cost_evaluator()

        self.crossover = srex if self.problem_data.num_vehicles > 1 else ox

    def get_top_solutions(self, n: int = 5) -> list[Solution]:
        """
        Returns the top-n feasible solutions that also match committed customer prefixes.
        Ensures that returned solutions are unique by route structure.

        @param n Number of top feasible solutions to retrieve
        @return List of top-n feasible Solution instances
        """

        def is_prefix_in_route(route: list[int], prefix: list[int]) -> bool:
            if not prefix:
                return True
            it = iter(route)
            return all(c in it for c in prefix)

        def routes_signature(routes: list[list[int]]) -> tuple[tuple[int]]:
            """Helper to create a hashable signature from routes for uniqueness."""
            return tuple(sorted(tuple(route) for route in routes))

        feasible = [copy.deepcopy(sol) for sol in self.pop if sol.is_feasible()]
        feasible.sort(key=lambda sol: self.cost_eval.penalised_cost(sol))

        committed_feasible = []
        seen_signatures = set()

        for sol in feasible:
            matched_routes = {}
            used_route_indices = set()

            for vehicle_idx, prefix in self.vehicle_commits.items():
                for r_idx, route in enumerate(sol.routes()):
                    if r_idx in used_route_indices:
                        continue
                    if is_prefix_in_route(route, prefix):
                        matched_routes[vehicle_idx] = route
                        used_route_indices.add(r_idx)
                        break
                else:
                    break
            else:
                reordered = [matched_routes.get(i, []) for i in range(len(sol.routes()))]
                signature = routes_signature(reordered)
                if signature in seen_signatures:
                    continue  # skip duplicates
                seen_signatures.add(signature)
                committed_feasible.append(Solution(self.problem_data, reordered))

            if len(committed_feasible) == n:
                break

        return committed_feasible

    def generate_new_solutions(
            self, new_clients: list[int], top_solutions: list[Solution], num_random: int = 10) -> list[Solution]:
        """
        Generates new solution candidates:
          - Clones of top-ranked solutions with new clients injected arbitrarily.
          - Random solutions based on committed prefixes, with remaining clients distributed randomly.

        @param new_clients Internal client IDs to add
        @param top_solutions List of top existing solutions to base new ones on
        @param num_random Number of random solutions to generate
        @return List of new Solution instances
        """
        seeded_solutions = []

        # Generate solutions from top-ranked ones
        for sol in top_solutions:
            base_routes = [list(route) for route in sol.routes()]
            base_routes = apply_committed_prefixes(base_routes, self.vehicle_commits)
            num_routes = len(base_routes)

            for i, client in enumerate(new_clients):
                base_routes[i % num_routes].append(client)

            try:
                seeded_solutions.append(Solution(self.problem_data, base_routes))
            except RuntimeError:
                continue

        # Generate random solutions from committed prefixes
        total_needed = max(self.params.population.min_pop_size - len(seeded_solutions), num_random)
        random_solutions = []

        python_rng = random.Random(self.seed)  # ensure deterministic randomness

        for _ in range(total_needed):
            try:
                # Start each route with committed prefix
                base_routes = [list(self.vehicle_commits.get(i, []))
                               for i in range(self.problem_data.num_vehicles)]

                # Determine clients not yet committed
                committed = {client for prefix in self.vehicle_commits.values() for client in prefix}
                all_clients = set(range(1, self.problem_data.num_clients + 1))
                unassigned_clients = list(all_clients - committed)

                python_rng.shuffle(unassigned_clients)

                # Distribute randomly across routes
                for client in unassigned_clients:
                    vehicle = python_rng.randint(0, self.problem_data.num_vehicles - 1)
                    base_routes[vehicle].append(client)

                random_solutions.append(Solution(self.problem_data, base_routes))
            except RuntimeError:
                continue

        return seeded_solutions + random_solutions

    def update_internal_mappings_with_new_requests(self):
        """
        Updates internal<->external ID mappings to include newly revealed requests
        from request_storage. Ensures all clients are mapped correctly before usage.
        """
        max_internal = max(self.internal_to_request_id.keys(), default=0)
        offset = max_internal + 1

        for idx, (req_id, _) in enumerate(self.request_storage, start=offset):
            if req_id not in self.request_id_to_internal:
                internal_id = idx
                self.request_id_to_internal[req_id] = internal_id
                self.internal_to_request_id[internal_id] = req_id

    def remove_stale_solutions(self, new_clients: list[int]):
        """
        Removes from the population all solutions that do not serve any of the new clients.

        @param new_clients List of internal client IDs revealed this slice
        """
        survivors = []
        for sol in list(self.pop):
            all_clients = {client for route in sol.routes() for client in route}
            if any(client in all_clients for client in new_clients):
                survivors.append(sol)

        self.pop.clear()
        for sol in survivors:
            self.pop.add(sol, self.cost_eval)
