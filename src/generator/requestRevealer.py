import math
import random

class StochasticRequestRevealer:
    """
    @class StochasticRequestRevealer
    @brief Reveals customer requests over time based on a probabilistic model.

    This class simulates dynamic request appearance in a VRPTW setting.
    The probability of a request being revealed increases as the current time step approaches
    the request's time_window_start. Randomness is controlled via a seed for reproducibility.
    """

    def __init__(self, requests_dict, scale=10, seed=None):
        """
        @brief Constructor for StochasticRequestRevealer.

        @param requests_dict Dictionary of requests (request_id -> Request object).
        @param scale Controls the steepness of the appearance probability function.
                     Lower values cause requests to appear more sharply around time_window_start.
        @param seed Random seed for reproducibility.
        """

        # small value: scale in [2,5]
        # medium values: scale in [5,20]
        # large values: scale in [20,50]

        self.current_time_step = 0
        self.pending = dict(requests_dict)
        self.released = {}
        self.scale = scale
        self.random = random.Random(seed)  # Dedicated RNG for reproducibility

    def appearance_probability(self, release_time):
        """
        @brief Computes the probability of a request appearing at a given time step.

        @param current_time The current time step of the simulation.
        @param release_time The time_window_start of the request.
        @return Probability value between 0 and 1.
        """
        delta = release_time - self.current_time_step
        return 1 / (1 + math.exp(delta / self.scale))

    def get_new_requests(self):
        """
        @brief Returns requests that are probabilistically released at the current time step.

        @param current_time_step The current time step of the simulation.
        @return Dictionary of newly released requests (request_id -> Request).
        """
        new_requests = {}
        to_delete = []

        for req_id, req in self.pending.items():
            p = self.appearance_probability(self.current_time_step, req.time_window_start)
            if self.random.random() < p:
                new_requests[req_id] = req
                to_delete.append(req_id)

        for req_id in to_delete:
            self.released[req_id] = self.pending.pop(req_id)

        return new_requests

    def reveal_initial_requests(self, amount):
        """
        @brief Instantly reveals an initial batch of requests for planning.

        @param amount - Number of requests to reveal at time step 0.
        @return Dictionary of revealed requests (request_id -> Request).
        """
        n = min(amount, len(self.pending))
        initial_ids = self.random.sample(list(self.pending.keys()), n)

        initial_releases = {req_id: self.pending[req_id] for req_id in initial_ids}
        for req_id in initial_ids:
            self.released[req_id] = self.pending.pop(req_id)

        return initial_releases
