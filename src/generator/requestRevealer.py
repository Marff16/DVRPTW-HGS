import math
import random

class StochasticRequestRevealer:
    """
    @class StochasticRequestRevealer
    @brief Reveals customer requests at their assigned available_time.

    Each request is assigned an available_time in [0, time_window_start] on initialization.
    Requests are revealed when the current time step reaches their available_time.
    """

    def __init__(self, requests_dict, dynamicity_level=0.0, seed=None):
        """
        @brief Constructor for StochasticRequestRevealer.

        @param requests_dict Dictionary of requests (request_id -> Request object).
        @param seed Random seed for reproducibility.
        """
        self.current_time_step = 0
        self.random = random.Random(seed)

        self.pending = {}
        self.released = {}

        self.seed = seed


        #Check whether the problem is dynamic already
        if requests_dict[1].available_time == None:
            # The amount of initial requests is determined by the dynamicity level
            self.amount_initial_release = len(requests_dict) - round(dynamicity_level * len(requests_dict))

            all_ids = list(requests_dict.keys())
            # All request with a tw starting at 0 HAVE to be in the inital release
            requests_with_tw_0 = [key for key, req in requests_dict.items() if
                                              req.time_window_start == 0]

            remaining_ids = set(requests_dict) - set(requests_with_tw_0)

            initial_ids = set(requests_with_tw_0).union(set(self.random.sample(list(remaining_ids), max(0, self.amount_initial_release - len(requests_with_tw_0)))))


            for req_id, req in requests_dict.items():
                if req_id in initial_ids:
                    req.available_time = 0
                else:
                    if req.time_window_start == 1:
                        req.available_time = 1
                    else:
                        req.available_time = self.random.randint(1, req.time_window_start)
                self.pending[req_id] = req

        else:
            if dynamicity_level != 0.0:
                print(f"You have passed a dlevel although the Problem is dynamic already\n")
            for req_id, req in requests_dict.items():
                self.pending[req_id] = req

    def get_new_requests(self):
        """
        @brief Returns requests whose available_time matches the current time step.

        @return Dictionary of newly released requests (request_id -> Request).
        """
        new_requests = {}
        to_delete = []

        for req_id, req in self.pending.items():
            if req.available_time == self.current_time_step:
                req.is_active = True
                new_requests[req_id] = req
                to_delete.append(req_id)

        for req_id in to_delete:
            self.released[req_id] = self.pending.pop(req_id)

        return new_requests
