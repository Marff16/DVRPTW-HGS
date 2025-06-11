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
from pyvrp.stop import MaxRuntime
from pyvrp.solve import SolveParams, solve
from pyvrp.diversity import broken_pairs_distance as bpd

from src.algorithm.PyVRP import PyVRP
from src.algorithm.ACSKM import split_time_interval

def _to_problem_data(problem):
    pyvrp = PyVRP(problem)
    data = pyvrp.model.data()
    return data

def get_solver(problem, seed=42):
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
    def __init__(self, problem, seed=None, t_working_day=100, amount_slices=50):
        self.problem = problem
        self.seed = seed

        self.solver = get_solver(problem, seed)

        self.max_time = problem.max_time
        self.time_slice_duration = problem.max_time // amount_slices
        self.slice_cpu_time = t_working_day / amount_slices
        self.t_working_day = t_working_day
        self.amount_slices = amount_slices
        self.time_slices = split_time_interval(self.max_time, self.amount_slices)

        self.current_time_slice_idx = 0
        self.current_time_slice = self.time_slices[self.current_time_slice_idx]

        # For storing requests that occur within time slices
        self.request_storage = []
        self.requests_done = {vehicle_id: [] for vehicle_id in self.problem.vehicles}
        self.seed = []


    def get_action(self, obs):
        # Extract relevant infos
        problem = obs["problem"]
        new_requests = obs["new_requests"]
        current_time = obs["current_time"]

        # First add new requests to the request_storage
        self.request_storage.extend(list(new_requests.items()))

        # Set vehicle actions to None
        actions = [None for vehicle in problem.vehicles]

        if current_time == 0:
            # Find an initial solution
            res = self.solver.run(stop=MaxRuntime(self.slice_cpu_time), collect_stats=False, display=True)
            # clear the storage
            self.request_storage = []


        elif current_time >= self.current_time_slice[1]:
            # We have reached a new time slice -> update
            self.update_time_slice()

            # If there has been new cargo -> integrate
            if self.request_storage:
                # Update solver Object -> not quite sure how exactly
                # What can we keep and what not (how to update the current time in the algo?)
                self.solver = get_solver(problem)

                # Find new solution
                res = self.solver.run(stop=MaxRuntime(self.slice_cpu_time), collect_stats=False, display=False)
                # WIP
                pass

        vehicles = problem.vehicles
        requests = problem.requests


        vehicle_actions = {vehicle_id: None for vehicle_id in vehicles}

        return vehicle_actions

    def update_time_slice(self):
        self.current_time_slice_idx += 1
        self.current_time_slice = self.time_slices[self.current_time_slice_idx]

