import numpy as np
import math

from src.problem.problem import Problem

class DVRPTW_Env:
    def __init__(self, problem:Problem, policy):
        self.problem = problem
        self.policy = policy

        self.current_time = 0
        self.current_vehicles = problem.vehicles
        self.current_requests = problem.requests
        self.current_routes = problem.distance_matrix

        self.finished_requests = []
        self.missed_requests = []


    def reset(self):
        self.current_time = 0

    def step(self, obs):
        # update vehicles position, request status, ...
        infos = {}

        # Get the action and the changes
        action = self.policy.get_action(obs, self.current_time)
        self.update_observation(action)
        self.current_time += 1
        return obs, infos


    def render(self):
        #WIP#
        pass

    def update_observation(self, obs):
        problem = self.problem
