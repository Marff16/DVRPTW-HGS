import copy
import random
import math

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

            self.current_solution = self.solver.run(stop=MaxRuntime(2), init=True)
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

                # First we need to figure out how many we want to get depending on the amount of feasible solutions
                num_top_feasible = self.get_num_top_solutions()

                top_feasible_solutions = self.get_top_solutions(num_top_feasible)

                new_clients = [self.request_id_to_internal[req_id] for req_id, _ in self.request_storage]
                self.remove_stale_solutions(new_clients)

                new_solutions = self.generate_new_solutions(new_clients, top_solutions=top_feasible_solutions)
                for sol in new_solutions:
                    self.pop.add(sol, self.cost_eval)

                # If there are too many solutions in the population remove the worst ones
                while len(self.pop) > self.params.population.max_pop_size:
                    self.pop.remove_worst()

                self.solver = GeneticAlgorithmAdapted(
                    self.problem_data, self.pm, self.rng, self.pop, self.ls, self.crossover,
                    new_solutions, self.params.genetic, committed_prefixes=self.vehicle_commits)

                self.current_solution = self.solver.run(stop=MaxRuntime(2), init=False)
                best = self.get_best_committed_feasible()
                self.convert_solution(best)
                self.update_projected_starting_times()
                self.request_storage.clear()

        return vehicle_actions

    def get_num_top_solutions(self):
        # Tunable knobs
        ELITE_FRAC = 0.25  # take ~25% of feasible
        MIN_ELITES = 3  # but never take fewer than 3 (if available)
        MAX_ELITES = 15  # and never take more than 15

        num_top_feasible = max(MIN_ELITES, min(MAX_ELITES, math.ceil(self.pop.num_feasible() * ELITE_FRAC)))
        return num_top_feasible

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

                # Prevent empty routes because Solution.cpp doesn't accept them within solutions
                routes_no_empty = [route for route in reordered if route]
                solution = Solution(self.problem_data, routes_no_empty)
                committed_feasible.append(solution)

            if len(committed_feasible) == n:
                break

        return committed_feasible

    def get_best_committed_feasible(self) -> Solution:
        """
        Returns the best-cost feasible solution that respects the committed route
        prefixes in self.vehicle_commits.  A solution respects the commits
        iff, for every vehicle i, the first len(prefix_i) clients of route i
        exactly match prefix_i (order matters).

        Search strategy:
        1. Scan population (and current GA best) for solutions already satisfying
           the prefixes. Keep the feasible one with minimum penalised cost.
        2. If none found, repair candidates by forcing the prefixes (prepend the
           committed clients and drop later duplicates) and re-build a Solution.
           Keep the feasible one with minimum penalised cost.
        3. Fallback: return self.current_solution.best (may violate prefixes).

        This function is read-only w.r.t. the Population: it does not mutate the
        stored individuals.
        """
        # Quick exit if no commits at all: just return GA's best.
        if not any(self.vehicle_commits.values()):
            return self.current_solution.best

        num_veh = self.problem_data.num_vehicles

        def _route_to_list(route_obj) -> list[int]:
            # Robustly convert a PyVRP Route to a Python list of client ints.
            # Works even if route_obj is already a list.
            if isinstance(route_obj, list):
                return route_obj
            return [c for c in route_obj]

        def _routes_start_with_prefix(sol: Solution, commits: dict[int, list[int]]) -> bool:
            if type(sol) is not Solution:
                sol = sol.solution
            routes = sol.routes()
            # Make sure we have at least num_veh; PyVRP solutions normally do.
            for vid in range(num_veh):
                prefix = commits.get(vid, [])
                if not prefix:
                    continue
                if vid >= len(routes):
                    return False  # missing route
                r_list = _route_to_list(routes[vid])
                if len(r_list) < len(prefix):
                    return False
                if r_list[:len(prefix)] != prefix:
                    return False
            return True

        def _clone_routes(sol: Solution) -> list[list[int]]:
            if type(sol) is not Solution:
                sol = sol.solution
            return [_route_to_list(r) for r in sol.routes()]

        # Assemble candidate pool: population + GA best (avoid duplicate add if object id matches).
        candidates = list(self.pop._feas)
        ga_best = self.current_solution.best
        if isinstance(ga_best, Solution) and all(ga_best is not cand for cand in candidates):
            candidates.append(ga_best)

        # Pass 1: look for already-good committed solutions.
        best_sol = None
        best_cost = float("inf")
        for sol in candidates:
            if _routes_start_with_prefix(sol, self.vehicle_commits):
                cost = self.cost_eval.penalised_cost(sol)
                if cost < best_cost:
                    best_cost = cost
                    best_sol = sol

        if best_sol is not None:
            return best_sol

        # Pass 2: try repairing by forcing prefixes.
        repaired_best = None
        repaired_best_cost = float("inf")
        for sol in candidates:
            try:
                routes = _clone_routes(sol)
                routes = apply_committed_prefixes(routes, self.vehicle_commits)
                repaired = Solution(self.problem_data, routes)
            except RuntimeError:
                # Invalid construction (capacity, index, etc.) -> skip
                continue

            if repaired.is_feasible():
                cost = self.cost_eval.penalised_cost(repaired)
                if cost < repaired_best_cost:
                    repaired_best_cost = cost
                    repaired_best = repaired

        if repaired_best is not None:
            return repaired_best

        # Nothing feasible that respects commits; fallback to GA's best.
        return self.current_solution.best

    def generate_new_solutions(self, new_clients: list[int], top_solutions: list[Solution]) -> list[Solution]:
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
            new_routes = self.add_new_clients(sol, new_clients)
            sol_new = Solution(self.problem_data, new_routes)
            base_routes = [list(route) for route in sol_new.routes()]

            try:
                seeded_solutions.append(Solution(self.problem_data, base_routes))
            except RuntimeError:
                continue

        # Generate random solutions from committed prefixes
        total_needed = self.params.population.min_pop_size - len(seeded_solutions) + 20
        random_solutions = []

        python_rng = random.Random(self.seed)  # ensure deterministic randomness

        while len(random_solutions) < total_needed:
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

    def add_new_clients(self, sol, new_clients: list[int]) -> Solution:
        routes = [list(route) for route in sol.routes()]
        # Calculate the average distance of the new clients to the route and then insert
        for client in new_clients:
            avg_dists = []
            for route_id, route in enumerate(routes):
                # Convert internal indices to request IDs
                client_id = self.internal_to_request_id[client]
                route_clients = [self.internal_to_request_id[j] for j in route]

                # Calculate average distance
                distances = [self.problem.distance_matrix[client_id][j_id] for j_id in route_clients]
                avg_dist_route = sum(distances) / len(distances) if distances else float('inf')
                avg_dists.append(avg_dist_route)

            # Find the route index with the minimum average distance
            min_idx = avg_dists.index(min(avg_dists))

            rng = random.Random(self.seed)  # Create reproducible RNG
            idx = rng.randint(len(self.vehicle_commits[min_idx]), len(routes[min_idx]))  # Pick random insert position (keeping the commits in mind)
            routes[min_idx].insert(idx, client)

        return routes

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

    def calculate_solution_cost(self, sol: Solution) -> float:
        """
        Total raw travel distance of `sol` using *your* problem distance matrix.
        Depot is assumed to be node 0 (start & end for every route).

        Parameters
        ----------
        sol : Solution
            PyVRP solution with internal client IDs (1..n).

        Returns
        -------
        float
            Sum over all routes: 0 -> clients... -> 0.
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
            # visit each internal client in the PyVRP Route
            for internal_client in route:
                req_id = self.internal_to_request_id[internal_client]
                total += dist(prev, req_id)
                prev = req_id
            # return to depot
            total += dist(prev, depot_id)

        return total

    def print_routes_with_initial_ids(self, routes):
        new_routes = []
        for route in routes:
            new_route = []
            for client in route:
                new_route.append(self.internal_to_request_id[client])
            new_routes.append(new_route)

        for idx, route in enumerate(new_routes, start=1):
            print(f"Route {idx}: {route}")

    def print_k_best_solutions_in_population(self, k=5):
        """
        Prints the k best (lowest penalised cost) feasible solutions in the population,
        displaying routes with original request IDs and their total cost (using calculate_solution_cost).
        """
        # Collect all feasible solutions, sort by penalised cost
        feasible = [sol for sol in self.pop if sol.is_feasible()]
        feasible.sort(key=lambda sol: self.cost_eval.penalised_cost(sol))

        for idx, sol in enumerate(feasible[:k], start=1):
            print(f"\nSolution {idx}:")
            # Convert and print routes with external IDs
            routes = [[self.internal_to_request_id[client] for client in route] for route in sol.routes()]
            for ridx, route in enumerate(routes, start=1):
                print(f"  Route {ridx}: {route}")
            total_cost = self.calculate_solution_cost(sol)
            print(f"  Total travel distance: {total_cost:.2f}")
            print(f"  Penalised cost: {self.cost_eval.penalised_cost(sol):.2f}")

    def route_cost(self, route):
        if not route:
            return 0
        cost = self.problem.distance_matrix[0][route[0]]
        for i in range(len(route) - 1):
            cost += self.problem.distance_matrix[route[i]][route[i + 1]]
        cost += self.problem.distance_matrix[route[-1]][0]
        return cost