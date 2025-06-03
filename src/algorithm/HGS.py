import pyvrp
import math
import os

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Collection
from pyvrp.GeneticAlgorithm import GeneticAlgorithm, GeneticAlgorithmParams
from pyvrp import Model, read
from pyvrp.PenaltyManager import PenaltyManager, PenaltyParams
from pyvrp.Population import Population, PopulationParams
from pyvrp._pyvrp import ProblemData, RandomNumberGenerator, Solution
from pyvrp.search import LocalSearch, compute_neighbours
from pyvrp.crossover import ordered_crossover as ox
from pyvrp.crossover import selective_route_exchange as srex
from pyvrp.stop import MaxIterations
from pyvrp.solve import SolveParams, solve
from pyvrp.diversity import broken_pairs_distance as bpd

from src.algorithm.PyVRP import PyVRP

def _to_problem_data(problem):
    pyvrp = PyVRP(problem)
    data = pyvrp.model.data()
    return data

def get_solver(problem, seed):
    # Converts the custom Problem object into internal ProblemData format
    problem_data = _to_problem_data(problem)

    # Loads default solving parameters (e.g., population size, operators, penalties)
    params: SolveParams = SolveParams()

    # Initializes the random number generator with the provided seed
    rng = RandomNumberGenerator(seed=seed)

    # Precomputes neighborhood structure used for local search
    neighbours = compute_neighbours(problem_data, params.neighbourhood)

    # Initializes local search engine with neighborhood and random generator
    ls = LocalSearch(problem_data, rng, neighbours)

    # Adds node-level operators to the local search (e.g., relocate, swap)
    for node_op in params.node_ops:
        ls.add_node_operator(node_op(problem_data))

    # Adds route-level operators to the local search (e.g., merge, split)
    for route_op in params.route_ops:
        ls.add_route_operator(route_op(problem_data))

    # Initializes penalty manager to handle constraint violations (e.g., capacity, time windows)
    pm = PenaltyManager.init_from(problem_data, params.penalty)

    # Initializes the population object using the problem and population parameters
    pop = Population(bpd, params.population)

    # Generates initial random solutions to seed the population
    init = [
        Solution.make_random(problem_data, rng)
        for _ in range(params.population.min_pop_size)
    ]

    # Selects the crossover operator: SREX for VRP, OX for TSP-like problems
    crossover = srex if problem_data.num_vehicles > 1 else ox

    # Prepares arguments and initializes the Genetic Algorithm
    gen_args = (problem_data, pm, rng, pop, ls, crossover, init, params.genetic)
    solver = GeneticAlgorithm(*gen_args)

    # Returns the configured Genetic Algorithm instance
    return solver

class HGS:
    def __init__(self, problem, seed=None, time_slice_duration=100):
        self.problem = problem
        self.seed = seed

        self.solver = get_solver(problem, seed)

        self.max_time = problem.max_time
        self.time_slice_duration = time_slice_duration
        self.amount_slices = math.ceil(self.max_time / self.time_slice_duration)
        self.time_slices = []

    def get_action(self, obs):
        # in this case obs = problem
        problem = obs["problem"]

        vehicles = problem.vehicles
        requests = problem.requests


        vehicle_actions = {vehicle_id: None for vehicle_id in vehicles}

        return vehicle_actions

