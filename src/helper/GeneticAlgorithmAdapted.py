import time
import numpy as np

from pyvrp.GeneticAlgorithm import GeneticAlgorithm
from pyvrp.diversity import broken_pairs_distance as bpd
from pyvrp._pyvrp import Solution, Route
from pyvrp.Result import Result
from pyvrp.Statistics import Statistics
from pyvrp.ProgressPrinter import ProgressPrinter
from pyvrp import crossover
from pyvrp.search import _search
from pyvrp._pyvrp import SubPopulation
from itertools import combinations

class GeneticAlgorithmAdapted(GeneticAlgorithm):
    def __init__(self, data, pm, rng, pop, ls, crossover, init, params, problem, track_iterations = False, committed_prefixes=None):
        super().__init__(data, pm, rng, pop, ls, crossover, init, params)
        self.committed_prefixes = committed_prefixes or {}
        self.problem = problem
        self.div = 0

        # Nur aktivieren, wenn gewünscht
        self.track_iterations = track_iterations
        if self.track_iterations:
            self.iterations_results_vehicles = []
            self.iterations_results_costs = []
            self.iterations_results_feasible = []
            self.iterations_results_diversity = []
            self.iterations_results_dist = []

    def make_prefixes(self, d: dict[int, dict]) -> dict[int, _search.VehicleCommitInfo]:
        out = {}
        for k, v in d.items():
            info = _search.VehicleCommitInfo()
            info.type = v["type"]
            info.commits = v["commits"]
            out[k] = info
        return out

    def _build_routes_with_vehicle_types(self, base_routes: list[list[int]]) -> list[Route]:
        """
        Baut aus Visits die korrekten Route-Objekte und weist dabei den passenden VehicleType zu.
        Nutzt self.committed_prefixes[vidx]["type"].
        """
        routes_cpp = []

        for vidx, visits in enumerate(base_routes):
            if not visits:
                continue

            if self.committed_prefixes and vidx in self.committed_prefixes:
                veh_type = self.committed_prefixes[vidx]["type"]
            else:
                # Fallback: nur ein VehicleType existiert
                if self._data.num_vehicle_types != 1:
                    raise RuntimeError(
                        f"No vehicle type info for vehicle {vidx}, but data defines "
                        f"{self._data.num_vehicle_types} vehicle types."
                    )
                veh_type = 0

            if veh_type >= self._data.num_vehicle_types:
                raise RuntimeError(
                    f"veh_type={veh_type} not valid, "
                    f"num_vehicle_types={self._data.num_vehicle_types}"
                )

            routes_cpp.append(Route(self._data, visits, veh_type))

        return routes_cpp

    def _ensure_feasible_solution_exists(self):
        if self._pop.num_feasible() == 0:
            raise RuntimeError("No feasible solution exists in the population.")

    def run(self, stop, collect_stats=True, display=False, init=False):
        print_progress = ProgressPrinter(should_print=display, display_interval=0)
        print_progress.start(self._data)

        start = time.perf_counter()
        stats = Statistics(collect_stats=collect_stats)
        iters = 0
        iters_no_improvement = 1

        if init:
            for sol in self._initial_solutions:
                self._pop.add(sol, self._cost_evaluator)

        while not stop(self._cost_evaluator.cost(self._best)):
            iters += 1
            if iters_no_improvement == self._params.num_iters_no_improvement:
                print_progress.restart()
                iters_no_improvement = 1
                self._pop.clear()

                for sol in self._initial_solutions:
                    self._pop.add(sol, self._cost_evaluator)

            curr_best = self._cost_evaluator.cost(self._best)

            # Get two parents
            parents = self._pop.select(self._rng, self._cost_evaluator)

            # This calls selective_route_exchange.cpp
            # Still is the same as parents if there is no committed_prefixes
            suffix_solution = (self.get_suffix_solution(parents[0], iters), self.get_suffix_solution(parents[1], iters))
            offspring = crossover.selective_route_exchange(suffix_solution, self._data, self._cost_evaluator, self._rng, self.committed_prefixes)
            offspring.is_feasible()

            # This adds the offspring to the population
            self._improve_offspring(offspring)

            new_best = self._cost_evaluator.cost(self._best)
            if new_best < curr_best:
                iters_no_improvement = 1
            else:
                iters_no_improvement += 1

            stats.collect_from(self._pop, self._cost_evaluator)
            print_progress.iteration(stats)

            # ---- Iterations-Tracking ----
            if self.track_iterations:
                num_trips = self._best.num_trips()
                sol_cost = self._best.distance_cost() / 10
                is_feasible = self._best.is_feasible()
                # Only track if something changes
                if (
                    not self.iterations_results_vehicles or
                    num_trips <= self.iterations_results_vehicles[-1]["num_vehicles"] or
                    sol_cost <= self.iterations_results_costs[-1]["sol_cost"] or
                    is_feasible != self.iterations_results_feasible[-1]["feasible"]
                ):

                    # repeat the old result at iters-1 (only if something was stored before)
                    if self.iterations_results_vehicles:
                        self.iterations_results_feasible.append({
                            "iters": iters - 1,
                            "feasible": self.iterations_results_feasible[-1]["feasible"],
                        })
                        self.iterations_results_vehicles.append({
                            "iters": iters - 1,
                            "num_vehicles": self.iterations_results_vehicles[-1]["num_vehicles"],
                        })
                        self.iterations_results_costs.append({
                            "iters": iters - 1,
                            "sol_cost": self.iterations_results_costs[-1]["sol_cost"],
                        })


                    # now store the current result
                    self.iterations_results_feasible.append({"iters": iters, "feasible": is_feasible})
                    self.iterations_results_vehicles.append({"iters": iters, "num_vehicles": num_trips})
                    self.iterations_results_costs.append({"iters": iters, "sol_cost": sol_cost})

                    iterations = iters - 1
                    if iterations % 20 == 0:
                        amount_pop = self._pop.num_feasible() + self._pop.num_infeasible()
                        self.iterations_results_diversity.append({"iters": iters, "diversity": self.average_bpd_population()})
                        self.iterations_results_dist.append({"iters": iters, "amount_feasible": round(self._pop.num_feasible()/amount_pop,3)})

        end = time.perf_counter() - start
        print(f"We ran {iters} Iterations")
        self._ensure_feasible_solution_exists()
        res = Result(self._best, stats, iters, end)
        print_progress.end(res)
        return res

    def _improve_offspring(self, sol: Solution):
        def is_new_best(sol):
            cost = self._cost_evaluator.cost(sol)
            return cost < self._cost_evaluator.cost(self._best)

        sol = self._search(sol, self._cost_evaluator)

        self._pop.add(sol, self._cost_evaluator)
        self._pm.register(sol)

        if is_new_best(sol):
            self._best = sol

        if not sol.is_feasible() and self._rng.rand() < self._params.repair_probability:
            sol = self._search(sol, self._pm.booster_cost_evaluator())

            if sol.is_feasible():
                self._pop.add(sol, self._cost_evaluator)
                self._pm.register(sol)

            if is_new_best(sol):
                self._best = sol

    def get_suffix_solution(self, sol: Solution, iteration: int) -> Solution:
        """
        Returns a new solution where all committed prefixes (self.committed_prefixes)
        are removed from the routes. The remaining suffixes are kept.

        Each entry in self.committed_prefixes has the form:
            { vidx: {"type": int, "commits": list[int]} }

        For each committed prefix: search a route that starts with it.
        If none is found, raise an error.
        """
        routes: list[list[int]] = []
        used_routes = set()

        # 1) Handle all committed prefixes
        for vidx, info in self.committed_prefixes.items():
            prefix = info["commits"]
            if not prefix:  # leere Prefixes überspringen
                continue

            found = False
            for r_idx, route in enumerate(sol.routes()):
                if r_idx in used_routes:
                    continue  # don't reuse the same route twice

                if len(route) >= len(prefix) and all(route[i] == prefix[i] for i in range(len(prefix))):
                    # match found
                    suffix = [route[i] for i in range(len(prefix), len(route))]
                    if suffix:
                        routes.append(suffix)
                    used_routes.add(r_idx)
                    found = True
                    break

            if not found:
                raise ValueError(
                    f"[SuffixBuilder] Could not find any route starting with prefix {prefix} "
                    f"(veh {vidx}) at iteration {iteration}."
                )

        # 2) Add all other routes (those without committed prefixes)
        for r_idx, route in enumerate(sol.routes()):
            if r_idx not in used_routes:
                routes.append(list(route))

        # 3) Build C++ routes with vehicle types
        routes_cpp = self._build_routes_with_vehicle_types(routes)
        return Solution(self._data, routes_cpp)

    def average_bpd_population(self) -> float:
        """
        Computes the average Broken Pairs Distance (BPD) over all
        solutions in the population (feasible + infeasible).
        Uses itertools.combinations for efficiency.
        """
        solutions = [item.solution for item in self._pop._feas] + \
                    [item.solution for item in self._pop._infeas]

        n = len(solutions)
        if n < 2:
            return 0.0

        total = sum(bpd(sol1, sol2) for sol1, sol2 in combinations(solutions, 2))
        count = n * (n - 1) // 2  # Anzahl Paare

        return total / count





