from pyvrp.GeneticAlgorithm import GeneticAlgorithm
from pyvrp._pyvrp import Solution

class GeneticAlgorithmAdapted(GeneticAlgorithm):
    """
    GeneticAlgorithm subclass that enforces fixed route prefixes per vehicle.
    Used for dynamic VRP settings with committed subroutes.

    @param data PyVRP ProblemData instance
    @param pm PenaltyManager
    @param rng RandomNumberGenerator
    @param pop Population
    @param ls LocalSearch instance
    @param crossover Crossover operator (e.g., srex or ox)
    @param init Initial population
    @param params GeneticAlgorithmParams
    @param committed_prefixes Optional dictionary of vehicle -> list of committed client IDs
    """
    def __init__(self, data, pm, rng, pop, ls, crossover, init, params, committed_prefixes=None):
        super().__init__(data, pm, rng, pop, ls, crossover, init, params)
        self.committed_prefixes = committed_prefixes or {}

    def _apply_committed_prefixes(self, solution: Solution) -> Solution:
        """
        Modifies the given solution to preserve the committed client prefixes per route.

        @param solution A PyVRP Solution object
        @return Modified Solution with committed prefixes enforced
        """
        if not self.committed_prefixes:
            return solution

        # Extract current route structure
        new_routes = []
        original_routes = solution.routes()

        for i, route in enumerate(original_routes):
            prefix = self.committed_prefixes.get(i, [])
            remaining = [client for client in route if client not in prefix]
            new_routes.append(prefix + remaining)

        return Solution(self.data, new_routes)

    def _evaluate_and_add(self, solution: Solution):
        """
        Evaluates and adds the given solution to the population.
        Applies committed route constraints if needed.

        @param solution A PyVRP Solution
        """
        solution = self._apply_committed_prefixes(solution)
        self._evaluate(solution)
        self._add_to_population(solution)

    def _crossover(self, parent1: Solution, parent2: Solution) -> Solution:
        """
        Applies crossover operator and enforces committed prefixes.

        @param parent1 First parent solution
        @param parent2 Second parent solution
        @return Offspring solution
        """
        offspring = self.crossover(self.data, parent1, parent2, self.rng)
        return self._apply_committed_prefixes(offspring)
