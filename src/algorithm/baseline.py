class Baseline:
    def __init__(self, obs, seed=None):
        self.problem = obs
        self.seed = seed

    def get_action(self, obs, new_requests, time_step):
        # in this case obs = problem

        vehicles = obs.vehicles
        requests = obs.requests

        vehicle_actions = {vehicle_id: None for vehicle_id in vehicles}

        return vehicle_actions
