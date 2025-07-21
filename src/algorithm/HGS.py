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

def _to_problem_data(problem):
    pyvrp = PyVRP(problem)
    data = pyvrp.model.data()
    return data

def _split_time_interval(N, m):
    # N is total time
    # m is number of intervals
    base = N // m
    remainder = N % m

    intervals = []
    start = 0

    for i in range(m):
        # Add 1 to some intervals if there's a remainder
        length = base + 1 if i < remainder else base
        end = start + length
        intervals.append((start, end))
        start = end

    return intervals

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

        # Initialisierung Solver, Daten, etc.
        self.problem_data = _to_problem_data(problem)
        self.rng = RandomNumberGenerator(seed=seed)
        self.params = SolveParams()
        self.neighbours = compute_neighbours(self.problem_data, self.params.neighbourhood)
        self.ls = LocalSearch(self.problem_data, self.rng, self.neighbours)
        for node_op in self.params.node_ops:
            self.ls.add_node_operator(node_op(self.problem_data))
        for route_op in self.params.route_ops:
            self.ls.add_route_operator(route_op(self.problem_data))

        self.pm = PenaltyManager.init_from(self.problem_data, self.params.penalty)
        self.cost_eval = self.pm.cost_evaluator()
        self.pop = Population(bpd, self.params.population)
        self.crossover = srex if self.problem_data.num_vehicles > 1 else ox

        self.max_time = problem.max_time
        self.time_slice_duration = problem.max_time // amount_slices
        self.slice_cpu_time = t_working_day / amount_slices
        self.amount_slices = amount_slices
        self.time_slices = _split_time_interval(self.max_time, self.amount_slices)

        self.projected_arrival_times = {request_id: float("inf") for request_id in problem.requests}

        self.current_time_slice_idx = 0
        self.current_time_slice = self.time_slices[0]

        self.request_storage = []
        self.current_solution = None

    def get_action(self, obs):
        # Extract relevant infos
        problem, new_requests, current_time = self.get_relevant_info(obs)
        self.problem.requests = dict(sorted(self.problem.requests.items()))

        # Add new requests to storage
        self.request_storage.extend(new_requests.items())

        vehicle_actions = {vehicle_id: None for vehicle_id in problem.vehicles}

        # Create initial solution
        if current_time == 0:
            init = [Solution.make_random(self.problem_data, self.rng)
                    for _ in range(self.params.population.min_pop_size)]
            for sol in init:
                # Add solutions to population
                self.pop.add(sol, self.cost_eval)

            # Init the Genetic algorithm
            self.solver = GeneticAlgorithm(self.problem_data, self.pm, self.rng, self.pop, self.ls, self.crossover, init, self.params.genetic)

            # Find initial solution
            self.current_solution = self.solver.run(stop=MaxRuntime(self.slice_cpu_time))

            # We first need to correct the ids, because the solver mixes them up
            self.convert_solution(self.current_solution.best)
            self.update_projected_starting_times()

            self.request_storage.clear()
            return vehicle_actions

        # New Time Slice: integrate new requests into current routes
        if current_time >= self.current_time_slice[1]:
            self.update_time_slice()

            # Commit nodes
            self.commitNodes()

            if self.request_storage:
                new_solutions = [Solution.make_random(self.problem_data, self.rng)
                                 for _ in range(5)]
                for sol in new_solutions:
                    self.pop.add(sol, self.cost_eval)

                while len(self.pop) > self.params.population.max_pop_size:
                    self.pop.remove_worst()

                self.solver = GeneticAlgorithm(self.problem_data, self.pm, self.rng, self.pop,
                                               self.ls, self.crossover, [], self.params.genetic)
                self.current_solution = self.solver.run(stop=MaxRuntime(self.slice_cpu_time))

                self.request_storage.clear()

        return vehicle_actions

    def convert_solution(self, solution: Solution):
        """
        Converts internal client IDs in the solution to original request IDs from the problem.
        Updates the solution in place.
        """
        # Mapping from internal pyvrp client index to original request ID
        # pyvrp uses 1-based client indices (0 = depot), so map internal index i -> original_id
        request_ids = list(self.problem.requests.keys())  # already sorted

        self.internal_to_request_id = {
            internal_id + 1: request_id
            for internal_id, request_id in enumerate(request_ids)
        }

        # Optional: store converted routes for inspection/debugging
        self.converted_routes = []

        for route in solution.routes():
            converted_route = [self.internal_to_request_id[client] for client in route]
            self.converted_routes.append(converted_route)

    def update_projected_starting_times(self):
        """
        Updates the projected arrival times of all customers based on the converted solution.
        """
        data = self.problem

        for route in self.converted_routes:
            time = 0

            # Depot first
            prev = data.depot.id
            for client in route:
                # driving time
                time += data.distance_matrix[prev][client]
                time = max(time, data.requests[client].time_window_start)  # earliest time window
                self.projected_arrival_times[client] = time
                time += data.requests[client].service_time
                prev = client

    def commitNodes(self):
        """
        Commits all nodes whose service start time is within or before the current time slice.
        Effectively, those requests should no longer be modified in future re-optimisations.
        """
        slice_end_time = self.current_time_slice[1]
        committed_requests = []

        for req_id, arrival_time in self.projected_arrival_times.items():
            if arrival_time <= slice_end_time:
                committed_requests.append(req_id)

        # Store commited nodes
        self.committed_requests = getattr(self, "committed_requests", set())
        self.committed_requests.update(committed_requests)

        # Optional: Remove from request storage
        self.request_storage = [
            (req_id, req) for (req_id, req) in self.request_storage
            if req_id not in self.committed_requests
        ]

    def get_relevant_info(self, obs):
        return obs["problem"], obs["new_requests"], obs["current_time"]

    def update_time_slice(self):
        self.current_time_slice_idx += 1
        if self.current_time_slice_idx < len(self.time_slices):
            self.current_time_slice = self.time_slices[self.current_time_slice_idx]

