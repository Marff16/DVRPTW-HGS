import copy
import math
from src.problem.vehicle import Status

class ACSKM:
    def __init__(self, problem, time_slice_duration=100, seed=None):
        self.problem = problem

        self.max_time = problem.max_time
        self.time_slice_duration = time_slice_duration
        self.amount_slices = math.ceil(self.max_time / self.time_slice_duration)
        self.time_slices = []

        for i in range(self.amount_slices):
            start_time = i * self.time_slice_duration
            end_time = min((i + 1) * self.time_slice_duration, self.max_time)
            self.time_slices.append((start_time, end_time))

        self.current_time_slice_idx = 0
        self.current_time_slice = self.time_slices[self.current_time_slice_idx]

        self.controller = Controller(problem)
        self.vehicle_routes = {vehicle_id: None for vehicle_id in self.problem.vehicles}

        # For storing requests that occur within time slices
        self.request_storage = []
        self.requests_done = {vehicle_id: [] for vehicle_id in self.problem.vehicles}
        self.seed = []


    def get_action(self, obs):
        # in this case obs = problem
        problem = obs["problem"]
        new_requests = obs["new_requests"]
        self.request_storage.extend(list(new_requests.items()))

        actions = [None for vehicle in problem.vehicles]

        if obs["current_time"] == 0:
            self.controller.heuristic.get_initial_solution(new_requests)
            for vehicle, route in zip(self.vehicle_routes.keys(), self.controller.heuristic.routes.values()):
                if not route:
                    self.vehicle_routes[vehicle] = [None]
                else:
                    self.vehicle_routes[vehicle] = route

            # clear the storage
            self.request_storage = []

        elif obs["current_time"] > self.current_time_slice[1]:
            self.current_time_slice_idx += 1
            self.current_time_slice = self.time_slices[self.current_time_slice_idx]

            if self.request_storage:
                self.controller.heuristic.insert_requests(dict(self.request_storage))
                self.request_storage = []

        for vehicle_id, route in self.controller.heuristic.routes.items():
            if route != [] and self.problem.vehicles[vehicle_id].current_status == Status.IDLE:
                if route:
                    for request in route:
                        if request not in self.requests_done[vehicle_id]:
                            actions[vehicle_id] = request
                            self.requests_done[vehicle_id].append(request)
                            break


        return actions

class Controller:
    def __init__(self, problem):
        self.problem = problem
        self.heuristic = TOHeuristic(problem)



class TOHeuristic:
    def __init__(self, problem, w1=0.4, w2=0.4, w3=0.2, w4=0.1, w5=0.9):
        # time-oriented heuristic parameters
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.w4 = w4
        self.w5 = w5

        self.problem = problem
        self.routes = {vehicle_id:[] for vehicle_id in problem.vehicles}
        self.requests_to_integrate = []
        self.requests_incorporated = []
        self.beginning_times = {}
        self.commited_requests = {}

    def get_initial_solution(self, requests):
        # Those will be all requests we somehow need to incorporate into the initial solution
        self.requests_to_integrate = copy.deepcopy(requests)

        # Set all beginning times to inf
        self.beginning_times = {request_id: float("inf") for request_id in self.problem.requests}

        for vehicle_id, route in self.routes.items():
            # temporary infos we store regarding the vehicle
            vehicle_position = 0
            vehicle_capacity = self.problem.vehicles[vehicle_id].capacity

            while self.requests_to_integrate:
                potential_request_for_vehicle = {}
                # Check whether we can extend the route
                can_extend = False
                for request_id, request in self.requests_to_integrate.items():
                    # Get service-, start-and travel time
                    service_time = 0 if vehicle_position == 0 else self.problem.requests[vehicle_position].service_time
                    start_time = 0 if vehicle_position == 0 else self.beginning_times[vehicle_position]
                    distance = self.problem.distance(vehicle_position, request_id)

                    time_on_arrival = start_time + service_time + distance

                    # Check whether you can reach the location in time and after it could get back to the depot in time (also capacity of course)
                    if time_on_arrival <= request.time_window_end and vehicle_capacity-request.demand >= 0 and time_on_arrival + request.service_time + self.problem.distance(request_id, 0) <= self.problem.depot.time_window_end:
                        m_score, start_time = self.calculate_m_score(vehicle_position, request)
                        potential_request_for_vehicle[request_id] = (m_score, start_time)
                        can_extend = True

                # Check whether we are done or need to keep going
                if not can_extend:
                    if self.routes[vehicle_id]:
                        # Return to depot
                        self.routes[vehicle_id].append(0)
                    break

                # Get request with lowest m_score
                best_request_id, (score, bj) = min(potential_request_for_vehicle.items(), key=lambda item: item[1][0])

                # Update position, time and capacity
                vehicle_position = best_request_id
                self.beginning_times[best_request_id] = bj
                vehicle_capacity -= self.problem.requests[best_request_id].demand

                self.requests_incorporated.append(best_request_id)
                self.requests_to_integrate.pop(best_request_id)
                self.routes[vehicle_id].append(best_request_id)

                # For the last insertion
                if not self.requests_to_integrate:
                    self.routes[vehicle_id].append(0)


    def commit_customers(self, current_time):
        for request_id, bi in self.beginning_times.items():
            # might also just be < not <=
            if bi <= current_time:
                self.commited_requests.append(request_id)
        
        
    def insert_requests(self, requests):

        insertions_to_complete = copy.deepcopy(requests)
        amount_requests_to_do = len(insertions_to_complete)

        while amount_requests_to_do > 0:
            best_insertion_spots = {}
            for request_id, request in insertions_to_complete.items():
                # Find best insertion spot
                best_spot, possible = self.find_best_insertion_spot(request)
                if possible:
                    c2_score = self.calculate_c2_score(best_spot, request_id)
                    best_insertion_spots[request_id] = (best_spot, c2_score)
                else:
                    # Insert into first empty route as fallback
                    for vehicle_id, route in self.routes.items():
                        if not route:  # route is an empty list
                            self.routes[vehicle_id].append(request.id)
                            self.beginning_times[request_id] = max(request.time_window_start, self.problem.distance(0, request.id))
                            self.routes[vehicle_id].append(0)
                            break
                amount_requests_to_do -= 1
            if best_insertion_spots:
                best_request_id = min(best_insertion_spots, key=lambda rid: best_insertion_spots[rid][1])
                self.insert_in_route(best_insertion_spots[best_request_id], best_request_id)



    def find_best_insertion_spot(self, request):
        # u: request
        u = request.id

        possible_insertions = []
        for r_idx, route in enumerate(self.routes.values()):
            insertion_spot_found = False
            # Get route tightness - which indicates the hardest deadline for a route (we can't lose more time than that if we want to integrate another request)
            tightness_of_route = float("inf")
            for i, bi in self.beginning_times.items():
                tightness_of_i = self.problem.requests[i].time_window_end - bi
                if tightness_of_i < tightness_of_route:
                    tightness_of_route = tightness_of_i

            for idx, i in enumerate(self.routes[r_idx][:-1]):
                if i in self.commited_requests:
                    continue
                else:
                    j = self.routes[r_idx][idx+1]

                    bi = self.beginning_times[i]
                    si = self.problem.requests[i].service_time
                    tiu = self.problem.distance(i,u)

                    # Starting time, service time and travel time of u
                    bu = bi + si + tiu
                    su = request.service_time
                    tuj = self.problem.distance(u,j)

                    # New time at j
                    bj = bi + si + self.problem.distance(i,j) if j==0 else self.beginning_times[j]
                    new_bj = bu + su + tuj
                    diff = new_bj - bj


                    tw_end = self.problem.depot.time_window_end if j == 0 else self.problem.requests[j].time_window_end
                    # Check if possible to insert
                    if bu + su + tuj <= tw_end and diff <= tightness_of_i:
                        score = self.calculate_c1_score(i, u, j, diff)
                        possible_insertions.append((i, j, r_idx, diff, score))
                        insertion_spot_found = True

        if insertion_spot_found:
            best_insertion = min(possible_insertions, key=lambda x: x[4])
        else:
            best_insertion = None

        return best_insertion, insertion_spot_found

    def insert_in_route(self, best_insertion_spot, u):
        i, j, r_idx, diff, score = best_insertion_spot[0]

        # Get the corresponding vehicle ID from r_idx
        vehicle_id = list(self.routes.keys())[r_idx]
        route = self.routes[vehicle_id]

        # Insert u between i and j
        i_index = route.index(i)
        route.insert(i_index + 1, u)

        # Compute and store beginning time of u
        bi = self.beginning_times[i]
        si = self.problem.requests[i].service_time
        distance_iu = self.problem.distance(i, u)
        bu = bi + si + distance_iu
        self.beginning_times[u] = bu

        # Mark as incorporated
        self.requests_incorporated.append(u)


    def calculate_c1_score(self, i, u, j, diff):

        tiu = self.problem.distance(i, u)
        tuj = self.problem.distance(u, j)
        tij = self.problem.distance(i, j)

        tiuj = self.w4 * (tiu + tuj - tij) + self.w5 * (diff)
        return tiuj

    def calculate_c2_score(self, best_spot, u):
        c2 = 2 * self.problem.distance(0, u) - best_spot[4]
        return c2
        
    def calculate_m_score(self, vehicle_position, request):
        # i: vehicle_position
        # j: request_id
        i = vehicle_position
        j = request.id

        bi = 0 if i==0 else self.beginning_times[vehicle_position]
        si = 0 if i==0 else request.service_time

        tij = self.problem.distance(i, j)

        bj = max(request.time_window_start, bi + si + tij)

        # 𝑣𝑖𝑗 measures the waiting time of the corresponding vehicle
        vij = bj - (bi + si)

        # 𝑢𝑖𝑗 measures the urgency of the delivery to customer j
        uij = request.time_window_end - (bi + si + tij)

        return self.w1 * tij + self.w2 * vij + self.w3 * uij, bj


