import numpy as np
import math
import matplotlib.pyplot as plt

from src.algorithm.baseline import Baseline
from src.algorithm.PyVRP import PyVRP
from src.algorithm.MACS_VRPTW import MACSVRPTW

from src.problem.problem import Problem


class DVRPTW_Env:
    def __init__(self, problem:Problem, policy_version, seed=42, render=False):
        self.problem = problem
        if policy_version == 0:
            self.policy = Baseline(self.problem, seed)
        elif policy_version == 1:
            self.policy = PyVRP(self.problem, seed)
        else:
            self.policy = MACSVRPTW(self.problem, seed)
        self.seed = seed

        self.current_time = 0
        self.current_vehicles = problem.vehicles
        self.current_requests = problem.requests
        self.current_routes = problem.distance_matrix

        self.finished_requests = []
        self.missed_requests = []

        self.render_on = render


    def reset(self):
        self.current_time = 0

    def step(self, obs, new_requests):
        self.problem = obs
        infos = {}

        # Get the action and the changes
        action = self.policy.get_action(obs, new_requests, self.current_time)

        # update vehicles position, request status, ...
        self.update_observation(action)

        if self.render_on:
            self.render()
        self.current_time += 1
        return obs, infos


    def render(self):
        """
                Plots customer and depot coordinates from a DVRPTW Problem instance.

                Customers: blue circles
                Depot: red star
                """
        x_coords = []
        y_coords = []
        labels = []

        for req_id, req in self.problem.requests.items():
            x_coords.append(req.customer.x)
            y_coords.append(req.customer.y)
            labels.append(str(req_id))

        plt.figure(figsize=(10, 10))

        # Plot customers
        plt.scatter(x_coords, y_coords, color='darkgreen', marker='o', s=30, label='Customers')

        # In case you want to see the ids of the requests
        # for x, y, label in zip(x_coords, y_coords, labels):
        #     plt.text(x + 0.5, y + 0.5, label, fontsize=9)

        # Plot depot
        depot_x = self.problem.depot.customer.x
        depot_y = self.problem.depot.customer.y
        plt.scatter(depot_x, depot_y, color='red', marker='D', s=100, label='Depot')
        # plt.text(depot_x + 0.5, depot_y + 0.5, "Depot", fontsize=10, color='red')

        plt.title(f"Location of Customer Requests and Depot at t = {self.current_time}", fontsize=15)
        plt.xlabel("X Coordinate", fontsize=15)
        tick_limit = math.ceil(self.problem.max_x/100)*100
        plt.xlim(0, tick_limit)
        plt.xticks(ticks=np.arange(0, tick_limit+1, step=100), fontsize=12)
        plt.ylabel("Y Coordinate", fontsize=15)
        plt.ylim(0, tick_limit)
        plt.yticks(ticks=np.arange(0, tick_limit+1, step=100), fontsize=12)
        plt.grid(True)
        plt.axis('equal')
        plt.legend(fontsize=12, bbox_to_anchor=(1.07, 1.1), loc='upper right')
        plt.show()
        plt.close()
        pass

    def update_observation(self, obs):
        self.problem = self.problem
