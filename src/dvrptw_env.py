import numpy as np
import math
import copy
import os
import matplotlib.pyplot as plt

from src.problem.problem import Problem
from src.problem.vehicle import Status


class DVRPTW_Env:
    def __init__(self, problem: Problem, seed=42, render=False, render_mode="video"):
        self.problem = problem
        self.seed = seed

        self.current_time = 0.0  # Use float for time
        self.current_vehicles = self.problem.vehicles
        self.current_requests = self.problem.requests
        self.current_travel_times = self.problem.distance_matrix

        self.vehicle_to_request = {}
        self.request_to_vehicle = {}

        self.vehicle_service_time = {}
        self.vehicle_arrival_time = {}

        # Store start and target positions instead of movement
        self.vehicle_trip_info = {}

        self.finished_requests = []
        self.missed_requests = []

        self.render_on = render
        self.render_mode = render_mode
        self.travel_history = {v_id: [0] for v_id in self.current_vehicles.keys()} if render else None
        self.frame_counter = 0 if render else None

        if self.render_on:
            self.render()

    def reset(self):
        self.current_time = 0.0

    def step(self, actions):
        infos = {}

        # Update the travel_history
        pure_actions = {vid: info["next_action"] for vid, info in actions.items()}
        if self.render_on:
            for index, action in pure_actions.items():
                if action is not None:
                    self.travel_history[index].append(action)

        # Update vehicles, requests, etc.
        self.update_observation(actions)

        infos["missed_requests"] = self.missed_requests
        infos["finished_requests"] = self.finished_requests

        if self.render_on:
            self.render()
        return self.problem, infos

    def render(self):
        x_coord_req = []
        y_coord_req = []
        labels_req = []

        for req_id, req in self.problem.requests.items():
            x_coord_req.append(req.customer.x)
            y_coord_req.append(req.customer.y)
            labels_req.append(str(req_id))

        plt.figure(figsize=(10, 10))

        # Plot customers
        plt.scatter(x_coord_req, y_coord_req, color='darkgreen', marker='o', s=20, label='Customers')

        # In case you want to see the ids of the requests
        for x, y, label in zip(x_coord_req, y_coord_req, labels_req):
            plt.text(x + 0.5, y + 0.5, label, fontsize=9)

        # Plot depot
        depot_x = self.problem.depot.customer.x
        depot_y = self.problem.depot.customer.y
        plt.scatter(depot_x, depot_y, color='red', marker='D', s=100, label='Depot')

        plt.plot([], [], marker='_', color='blue', label='Route')
        for route in self.travel_history.values():
            if route:
                # Extract x and y coordinates from the requests
                x_coords = [self.problem.requests[req_id].customer.x if req_id != 0 else self.problem.depot.customer.x
                            for req_id in route]
                y_coords = [self.problem.requests[req_id].customer.y if req_id != 0 else self.problem.depot.customer.y
                            for req_id in route]
                # Plotting the points and connecting them with a blue line
                plt.plot(x_coords, y_coords, marker='_', color='blue')

        plt.title(f"Location of Customer Requests and Depot at t = {self.current_time}", fontsize=15)
        plt.xlabel("X Coordinate", fontsize=15)
        tick_limit = math.ceil(self.problem.max_x / 100) * 100
        plt.xlim(0, tick_limit)
        plt.xticks(ticks=np.arange(0, tick_limit + 1, step=tick_limit / 10), fontsize=12)
        plt.ylabel("Y Coordinate", fontsize=15)
        plt.ylim(0, tick_limit)
        plt.yticks(ticks=np.arange(0, tick_limit + 1, step=tick_limit / 10), fontsize=12)
        plt.axis('equal')
        plt.legend(fontsize=12, bbox_to_anchor=(1.07, 1.13), loc='upper right')
        plt.grid(True)

        if self.render_mode == "video":
            # Save frame to disk
            os.makedirs("frames", exist_ok=True)
            plt.savefig(f"{os.getcwd()}/frames/{self.problem.name}_frame_{self.frame_counter:04d}.png")
            # Increment frame counter
            self.frame_counter += 1
        if self.render_mode == "human":
            plt.show()
        plt.close()

    def update_observation(self, actions):
        # Zeit schreitet in 10er-Schritten
        for i in range(10):
            self.current_time += 1
            self.current_requests = self.problem.requests

            for vehicle in self.current_vehicles.values():
                request_id = actions.get(vehicle.id)["next_action"]
                projected_times = actions.get(vehicle.id)["projected_times"]

                # Point of time where we planned to drive towards the request
                planned_start = projected_times[0] if projected_times is not None else None

                if vehicle.current_status == Status.IDLE:
                    if planned_start == self.current_time - 1:
                        if request_id is None:
                            if vehicle.is_active:
                                vehicle.time_waited += 1
                            continue

                        if not vehicle.is_active:
                            vehicle.is_active = True
                            vehicle.was_used = True
                            vehicle.timestamp_deployed = planned_start

                        request = self.problem.depot if request_id == 0 else self.problem.requests[request_id]
                        customer = request.customer
                        vehicle.current_customer = customer

                        dx, dy = vehicle.x - customer.x, vehicle.y - customer.y
                        distance = math.sqrt(dx * dx + dy * dy)
                        travel_time = max(int(math.floor(distance * 10)), 10)

                        arrival_time = self.current_time + travel_time - 1
                        self.vehicle_arrival_time[vehicle.id] = {
                            "request_id": request_id,
                            "arrival_time": arrival_time,
                        }

                        vehicle.current_status = Status.DRIVING
                        vehicle.current_customer = None
                        vehicle.x, vehicle.y = float("nan"), float("nan")

                        self.vehicle_to_request[vehicle.id] = {"vehicle_id": vehicle.id, "request_id": request_id}
                        self.request_to_vehicle[request_id] = {"vehicle_id": vehicle.id, "request_id": request_id}

                        vehicle.time_driven += distance

                    elif request_id is not None:
                        # In this case the projected arrival time is in the past (max 1 step which is no problem but it needs to be handled)
                        # This only happens within a route not at the very beginning

                        request = self.problem.depot if request_id == 0 else self.problem.requests[request_id]
                        customer = request.customer

                        dx, dy = vehicle.x - customer.x, vehicle.y - customer.y
                        distance = math.sqrt(dx * dx + dy * dy)
                        travel_time = max(int(math.floor(distance * 10)), 10)

                        arrival_time = planned_start + travel_time - 1

                        if arrival_time < self.current_time:
                            if arrival_time + 1 == self.current_time:
                                print(f"[WARNING]: Distance from Customer {vehicle.current_customer.id}: {vehicle.current_customer} to {request_id}: {request.customer} is {distance} -> Direct service")

                                vehicle.x = request.customer.x
                                vehicle.y = request.customer.y
                                vehicle.current_customer = request.customer

                                if request_id == 0:
                                    vehicle.current_status = Status.DONE
                                    vehicle.is_active = False
                                else:
                                    service_time = request.service_time * 10
                                    service_end_time = self.current_time + service_time
                                    self.vehicle_service_time[vehicle.id] = {
                                        "request_id": request_id,
                                        "service_end_time": service_end_time,
                                    }
                                    vehicle.time_served += service_time
                                    vehicle.current_status = Status.SERVICE
                            else:
                                raise ValueError("[ERROR]: This can only happen if distance != 1.")

                        else:
                            self.vehicle_arrival_time[vehicle.id] = {
                                "request_id": request_id,
                                "arrival_time": arrival_time,
                            }

                            vehicle.current_status = Status.DRIVING
                            vehicle.current_customer = None
                            vehicle.x, vehicle.y = float("nan"), float("nan")

                            self.vehicle_to_request[vehicle.id] = {"vehicle_id": vehicle.id, "request_id": request_id}
                            self.request_to_vehicle[request_id] = {"vehicle_id": vehicle.id, "request_id": request_id}

                            vehicle.time_driven += distance


                elif vehicle.current_status == Status.DRIVING:
                    arrival_info = self.vehicle_arrival_time[vehicle.id]
                    arrival_time = arrival_info["arrival_time"]

                    if self.current_time >= arrival_time:
                        request_id = self.vehicle_to_request[vehicle.id]["request_id"]
                        request = self.problem.depot if request_id == 0 else self.current_requests[request_id]

                        vehicle.x = request.customer.x
                        vehicle.y = request.customer.y
                        vehicle.current_customer = request.customer

                        if request_id == 0:
                            vehicle.current_status = Status.DONE
                            vehicle.is_active = False
                        else:
                            service_time = request.service_time * 10
                            service_end_time = self.current_time + service_time
                            self.vehicle_service_time[vehicle.id] = {
                                "request_id": request_id,
                                "service_end_time": service_end_time,
                            }
                            vehicle.time_served += service_time
                            vehicle.current_status = Status.SERVICE

                elif vehicle.current_status == Status.WAITING:
                    vehicle.time_waited += 10
                    request_id = self.vehicle_to_request[vehicle.id]["request_id"]
                    request = self.current_requests[request_id]

                    if self.current_time >= request.time_window_start * 10:
                        service_time = request.service_time * 10
                        self.vehicle_service_time[vehicle.id] = {
                            "request_id": request_id,
                            "service_end_time": self.current_time + service_time,
                        }
                        vehicle.time_served += service_time
                        vehicle.current_status = Status.SERVICE

                elif vehicle.current_status == Status.SERVICE:
                    service_info = self.vehicle_service_time[vehicle.id]
                    service_end_time = service_info["service_end_time"]

                    if self.current_time >= service_end_time:
                        request_id = service_info["request_id"]
                        if request_id != 0:
                            request = self.problem.requests[request_id]
                            request.is_active = False
                            request.is_done = True
                            self.finished_requests.append(request_id)
                            vehicle.done_customers.append(request.customer)
                            vehicle.capacity -= request.demand

                        vehicle.current_status = Status.IDLE

                elif vehicle.current_status == Status.DONE:
                    pass

            # Missed Requests prüfen
            missed_this_timestep = []
            for request in self.problem.requests.values():
                done_deadline = (request.time_window_end * 10) + (request.service_time * 10)
                if (
                        done_deadline < self.current_time or done_deadline > self.problem.max_time * 10
                ) and not request.is_done and not request.is_missed:
                    if request.id and request.is_active:
                        missed_this_timestep.append(request.id)
                        self.missed_requests.append(request.id)
                        request.is_active = False
                        request.is_missed = True

            if missed_this_timestep:
                pass
                #print(f"In timestep {self.current_time} you've missed requests: {missed_this_timestep}")

    def conditional_round_down(self, x):
        frac = x - math.floor(x)
        if frac < 0.5:
            return math.floor(x)
        return x