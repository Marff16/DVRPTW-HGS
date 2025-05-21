import pyvrp

class HGS:
    def __init__(self, obs, seed=None, time_slice_duration=100):
        self.problem = obs
        self.seed = seed
        self.time_slice_duration = time_slice_duration
        self.time_slices = []

    def get_action(self, obs):
        # in this case obs = problem
        problem = obs["problem"]

        vehicles = problem.vehicles
        requests = problem.requests

        vehicle_actions = {vehicle_id: None for vehicle_id in vehicles}

        return vehicle_actions