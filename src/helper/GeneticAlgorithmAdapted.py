import time

from pyvrp.GeneticAlgorithm import GeneticAlgorithm
from pyvrp._pyvrp import Solution
from pyvrp.Result import Result
from pyvrp.Statistics import Statistics
from pyvrp.ProgressPrinter import ProgressPrinter

class GeneticAlgorithmAdapted(GeneticAlgorithm):
    def __init__(self, data, pm, rng, pop, ls, crossover, init, params, committed_prefixes=None):
        super().__init__(data, pm, rng, pop, ls, crossover, init, params)
        self.committed_prefixes = committed_prefixes or {}

    def _apply_committed_prefixes(self, solution: Solution) -> Solution:
        if not self.committed_prefixes:
            return solution

        new_routes = []
        original_routes = solution.routes()

        for i, route in enumerate(original_routes):
            prefix = list(dict.fromkeys(self.committed_prefixes.get(i, [])))  # ensure uniqueness
            seen = set(prefix)
            remaining = [client for client in route if client not in seen and not seen.add(client)]
            new_routes.append(prefix + remaining)

        return Solution(self._data, new_routes)

    def run(self, stop, collect_stats=True, display=False):
        print_progress = ProgressPrinter(should_print=display)
        print_progress.start(self._data)

        start = time.perf_counter()
        stats = Statistics(collect_stats=collect_stats)
        iters = 0
        iters_no_improvement = 1

        for sol in self._initial_solutions:
            sol = self._apply_committed_prefixes(sol)
            self._pop.add(sol, self._cost_evaluator)

        while not stop(self._cost_evaluator.cost(self._best)):
            iters += 1

            if iters_no_improvement == self._params.nb_iter_no_improvement:
                print_progress.restart()
                iters_no_improvement = 1
                self._pop.clear()

                for sol in self._initial_solutions:
                    sol = self._apply_committed_prefixes(sol)
                    self._pop.add(sol, self._cost_evaluator)

            curr_best = self._cost_evaluator.cost(self._best)

            parents = self._pop.select(self._rng, self._cost_evaluator)
            offspring = self._crossover(parents, self._data, self._cost_evaluator, self._rng)
            offspring = self._apply_committed_prefixes(offspring)
            self._improve_offspring(offspring)

            new_best = self._cost_evaluator.cost(self._best)
            if new_best < curr_best:
                iters_no_improvement = 1
            else:
                iters_no_improvement += 1

            stats.collect_from(self._pop, self._cost_evaluator)
            print_progress.iteration(stats)

        end = time.perf_counter() - start
        res = Result(self._best, stats, iters, end)
        print_progress.end(res)
        return res

    def _improve_offspring(self, sol: Solution):
        def is_new_best(sol):
            cost = self._cost_evaluator.cost(sol)
            return cost < self._cost_evaluator.cost(self._best)

        sol = self._search(sol, self._cost_evaluator)
        sol = self._apply_committed_prefixes(sol)

        self._pop.add(sol, self._cost_evaluator)
        self._pm.register(sol)

        if is_new_best(sol):
            self._best = sol

        if not sol.is_feasible() and self._rng.rand() < self._params.repair_probability:
            sol = self._search(sol, self._pm.booster_cost_evaluator())
            sol = self._apply_committed_prefixes(sol)

            if sol.is_feasible():
                self._pop.add(sol, self._cost_evaluator)
                self._pm.register(sol)

            if is_new_best(sol):
                self._best = sol
