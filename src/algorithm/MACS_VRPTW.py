class MACSVRPTW:
    def __init__(self, obs, seed=None):
        self.problem = obs
        self.seed = seed

    def get_action(self, obs):
        # in this case obs = problem
        problem = obs["problem"]

        vehicles = problem.vehicles
        requests = problem.requests

        vehicle_actions = {vehicle_id: None for vehicle_id in vehicles}

        return vehicle_actions