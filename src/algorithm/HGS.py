import pyvrp
import math

class HGS:
    def __init__(self, problem, seed=None, time_slice_duration=100):
        self.problem = problem
        self.seed = seed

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