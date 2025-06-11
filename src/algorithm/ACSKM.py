import copy
import math
import random
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.problem.vehicle import Status


def split_time_interval(N, m):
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

class ACSKM:
    def __init__(self, problem, t_working_day=100, amount_slices=50):
        self.problem = problem

        self.max_time = problem.max_time
        self.time_slice_duration = problem.max_time / amount_slices
        self.amount_slices = amount_slices
        self.time_slices = []
        self.slice_cpu_time = t_working_day / amount_slices

        self.time_slices = split_time_interval(self.max_time, self.amount_slices)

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
            self.controller.acs.beginning_times = self.controller.heuristic.beginning_times

            for vehicle, route in zip(self.vehicle_routes.keys(), self.controller.heuristic.routes.values()):
                if not route:
                    self.vehicle_routes[vehicle] = [None]
                else:
                    self.vehicle_routes[vehicle] = route

            new_solution = self.controller.acs.run(self.controller.heuristic.routes, [])
            self.controller.heuristic.routes = new_solution
            # clear the storage
            self.request_storage = []

        elif obs["current_time"] > self.current_time_slice[1]:
            self.current_time_slice_idx += 1
            self.current_time_slice = self.time_slices[self.current_time_slice_idx]
            self.controller.heuristic.commit_requests(obs["current_time"])

            if self.request_storage:
                self.controller.heuristic.insert_requests(dict(self.request_storage))
                self.controller.acs.beginning_times = self.controller.heuristic.beginning_times

                new_solution = self.controller.acs.run(self.controller.heuristic.routes, self.controller.heuristic.committed_requests)
                self.controller.heuristic.routes = new_solution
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
        self.acs = ACS(problem)
        self.acs.w1, self.acs.w2, self.acs.w3 = self.heuristic.w1, self.heuristic.w2, self.heuristic.w3

class ACS:
    def __init__(self, problem, alpha=1.0, beta=1.0, q0=0.9, rho_local=0.9, rho_global=0.9, cl=20, num_ants=10, w1=0.4, w2=0.4, w3=0.2, seed=None):
        self.problem = problem
        self.alpha = alpha
        self.beta = beta
        self.q0 = q0
        self.rho_local = rho_local
        self.rho_global = rho_global
        self.cl = cl  # Top-cl nearest neighbors
        self.num_ants = num_ants
        self.pheromone = {}
        self.seed = seed
        self.routes = {}
        self.committed = []
        self.beginning_times = {}

        self.w1 = w1
        self.w2 = w2
        self.w3 = w3

        if seed:
            random.seed(seed)
            np.random.seed(seed)

    def initialize_pheromones(self):
        # Calculate LNNS (nearest neighbor solution total length)
        L_NN = self.calculate_nearest_neighbor_length()
        ns = len([r for r in self.problem.requests.values()])
        tau_0 = 1 / (ns * L_NN)
        self.tau_0 = tau_0

        # Initialize pheromone trails
        for i in self.problem.requests:
            for j in self.problem.requests:
                if i != j:
                    self.pheromone[(i, j)] = tau_0

    def calculate_nearest_neighbor_length(self):
        # Very basic NN heuristic for length estimation
        total_cost = 0.0
        for vehicle, route in self.routes.items():
            if not route or len(route) < 2:
                # No cost if route is empty or has less than 2 nodes
                continue
            # Sum distances between consecutive nodes in the route
            current=0
            for i in range(len(route)):
                total_cost += self.problem.distance(current, route[i])
                current = route[i]
        return total_cost

    def run(self, routes, committed):
        best_solution = None
        best_cost = float("inf")
        Sb = None
        self.routes = routes
        self.committed = committed
        self.initialize_pheromones()

        while not self.termination_criteria():
            all_solutions = []
            for _ in range(self.num_ants):
                solution = self.construct_solution()
                self.local_pheromone_update(solution)
                all_solutions.append(solution)

            best_ant_solution = min(all_solutions, key=lambda s: self.solution_cost(s))
            improved_sol = self.large_neighborhood_search_km(best_ant_solution)
            Sb_cost = self.solution_cost(improved_sol)

            if Sb_cost < best_cost:
                best_solution = Sb
                best_cost = Sb_cost

            self.global_pheromone_update(Sb)

        return best_solution

    def construct_solution(self):
        unassigned = list(set(self.problem.requests.keys()) - set(self.committed))

        # Insert already committed customers
        committed_routes = self.filter_committed_routes()

        for vehicle_id in committed_routes:
            position = 0
            while unassigned:
                next_request = self.select_next_request(vehicle_id, position, unassigned)
                if next_request is None:
                    break
                committed_routes[vehicle_id].append(next_request)
                position = next_request
                unassigned.remove(next_request)
            committed_routes[vehicle_id].append(0)  # Return to depot

        return committed_routes

    def filter_committed_routes(self):
        # Return the routes with only the already commited requests
        return {
            v: [0] + [n for n in r if n in self.committed]
            if r else []
            for v, r in self.routes.items()
        }

    def select_next_request(self, vehicle_id, current_pos, candidates):
        neighbors = sorted(candidates, key=lambda r: self.problem.distance(current_pos, r))[:self.cl]
        new_beginning_times = {neighbor: float("inf") for neighbor in neighbors}
        probabilities = []
        total = 0

        for s in neighbors:
            tau = self.pheromone.get((current_pos, s), self.tau_0)
            request = self.problem.requests[s]
            score, bj = self.calculate_m_score(current_pos, request)
            new_beginning_times[s] = bj
            eta = 1 / score
            val = (tau ** self.alpha) * (eta ** self.beta)
            probabilities.append((s, val))
            total += val

        if not probabilities:
            return None

        if random.random() < self.q0:
            max_neighbor = max(probabilities, key=lambda x: x[1])[0]
            self.beginning_times[max_neighbor] = new_beginning_times[max_neighbor]
            return max_neighbor
        else:
            r = random.random()
            cum_prob = 0.0
            for s, prob in probabilities:
                cum_prob += prob / total
                if r <= cum_prob:
                    return s
            return probabilities[-1][0]

    def local_pheromone_update(self, solution):
        for vehicle_route in solution.values():
            for i in range(len(vehicle_route) - 1):
                r, s = vehicle_route[i], vehicle_route[i+1]
                self.pheromone[(r, s)] = (1 - self.rho_local) * self.pheromone.get((r, s), self.tau_0) + self.rho_local * self.tau_0

    def global_pheromone_update(self, best_solution):
        L_gb = self.solution_cost(best_solution)
        for vehicle_route in best_solution.values():
            for i in range(len(vehicle_route) - 1):
                r, s = vehicle_route[i], vehicle_route[i+1]
                delta = self.rho_global / L_gb
                self.pheromone[(r, s)] = (1 - self.rho_global) * self.pheromone.get((r, s), self.tau_0) + delta

    def large_neighborhood_search_km(self, solution):
        t_cut = float('inf')
        # 1. Initialize t_cut (earliest service start time)
        for route in solution.values():
            for customer in route:
                if customer != 0:
                    req = self.problem.requests[customer]
                    t_cut = min(t_cut, req.time_window_start)

        # 2. Partition customers into sets A and B
        A_customers = set()
        B_customers = set()
        vehicle_route_map_A = {}  # vehicle_id -> last customer in A
        vehicle_route_map_B = {}  # vehicle_id -> first customer in B

        for vehicle_id, route in solution.items():
            for customer in route:
                if customer == 0:
                    continue
                req = self.problem.requests[customer]
                if req.time_window_start <= t_cut:
                    A_customers.add(customer)
                else:
                    B_customers.add(customer)

        # 4. Calculate initial total cost
        ans = self.solution_cost(solution)

        while True:
            # 3. Prepare sets A and B by vehicle last and first customers:
            A_vehicles = []
            A_last_customers = []
            B_vehicles = []
            B_first_customers = []

            # Identify vehicles in A and B by checking routes:
            for vehicle_id, route in solution.items():
                # last customer before depot in route that belongs to A
                last_cust = None
                for c in reversed(route):
                    if c != 0 and c in A_customers:
                        last_cust = c
                        break
                # first customer in route that belongs to B
                first_cust = None
                for c in route:
                    if c != 0 and c in B_customers:
                        first_cust = c
                        break

                if last_cust is not None:
                    A_vehicles.append(vehicle_id)
                    A_last_customers.append(last_cust)

                if first_cust is not None:
                    B_vehicles.append(vehicle_id)
                    B_first_customers.append(first_cust)

            if not A_last_customers or not B_first_customers:
                break  # No matching possible

            # Construct cost matrix for KM
            cost_matrix = np.zeros((len(A_last_customers), len(B_first_customers)))
            for i, a_cust in enumerate(A_last_customers):
                for j, b_cust in enumerate(B_first_customers):
                    cost_matrix[i, j] = self.problem.distance(a_cust, b_cust)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            cur = cost_matrix[row_ind, col_ind].sum()

            # 8-10: If better cost, update routes
            if cur < ans:
                ans = cur
                # Update routes according to matching
                new_solution = copy.deepcopy(solution)
                used_B_vehicles = set()

                for i, j in zip(row_ind, col_ind):
                    a_vehicle = A_vehicles[i]
                    b_vehicle = B_vehicles[j]

                    if b_vehicle in used_B_vehicles:
                        continue  # Each B vehicle only used once
                    used_B_vehicles.add(b_vehicle)

                    # Get old routes
                    a_route = new_solution[a_vehicle]
                    b_route = new_solution[b_vehicle]

                    # Find split points:
                    # - a_route ends with depot 0, last customer is A_last_customers[i]
                    # - b_route starts with B_first_customers[j]

                    # Remove depot from a_route end
                    if a_route[-1] == 0:
                        a_route = a_route[:-1]

                    # Remove depot from b_route start
                    if b_route[0] == 0:
                        b_route = b_route[1:]

                    # Merge routes
                    merged_route = a_route + b_route + [0]  # add depot at end

                    # Update solution with merged route
                    new_solution[a_vehicle] = merged_route
                    # Empty the route of b_vehicle since merged
                    new_solution[b_vehicle] = [0]

                solution = new_solution

            # 12-17: Move earliest customer in B to A, update t_cut
            if not B_customers:
                break

            earliest_b = min(B_customers, key=lambda c: self.problem.requests[c].time_window_start)
            B_customers.remove(earliest_b)
            A_customers.add(earliest_b)
            t_cut = self.problem.requests[earliest_b].time_window_start

            # Terminate if B empty
            if not B_customers:
                break

        return solution

    def solution_cost(self, solution):
        total = 0
        for route in solution.values():
            for i in range(len(route) - 1):
                total += self.problem.distance(route[i], route[i+1])
        return total

    def termination_criteria(self):
        # Example: fixed iteration or timeout
        return False  # Placeholder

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
        self.committed_requests = []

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


    def commit_requests(self, current_time):
        for request_id, bi in self.beginning_times.items():
            # might also just be < not <=
            if bi <= current_time:
                self.committed_requests.append(request_id)
        
        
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
                if i in self.committed_requests:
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


