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
        if self.render_on:
            for index, action in actions.items():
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

    def get_vehicle_time(self, vehicle):
        """Calculate current vehicle time as float"""
        return vehicle.timestamp_deployed + vehicle.time_waited + vehicle.time_driven + vehicle.time_served

    def update_observation(self, actions):
        self.current_time += 1.0
        self.current_requests = self.problem.requests

        # Process each vehicle
        for vehicle in self.current_vehicles.values():
            current_vehicle_time = self.get_vehicle_time(vehicle)

            if vehicle.current_status == Status.IDLE:
                request_id = actions.get(vehicle.id)
                if request_id is not None:
                    # Activate vehicle if needed
                    if not vehicle.is_active:
                        vehicle.is_active = True
                        vehicle.was_used = True
                        vehicle.timestamp_deployed = self.current_time - 1.0
                        current_vehicle_time = vehicle.timestamp_deployed

                    # Get destination
                    if request_id == 0:
                        request = self.problem.depot
                        customer = request.customer
                    else:
                        request = self.problem.requests[request_id]
                        customer = request.customer
                    vehicle.current_customer = request.customer

                    # Calculate travel distance and time
                    distance = math.sqrt((vehicle.x - customer.x) ** 2 + (vehicle.y - customer.y) ** 2)
                    travel_time = max(distance, 1.0)  # Minimum travel time of 1.0

                    # It could happen that right here that: self.current_time - current_vehicle_time > 1.
                    # If thats the case then a distance=time_driven where self.current_time - (current_vehicle_time + time_driven) < 0 would be problematic -> go into service mode immediately

                    if current_vehicle_time + travel_time < self.current_time:
                        # Store trip information - not necessary here
                        self.vehicle_trip_info[vehicle.id] = {
                            "start_x": vehicle.x,
                            "start_y": vehicle.y,
                            "end_x": customer.x,
                            "end_y": customer.y,
                            "start_time": current_vehicle_time,
                            "travel_time": travel_time
                        }

                        # We immediately arrive
                        vehicle.x = customer.x
                        vehicle.y = customer.y

                        # Immediately increase the vehicle.time_driven by travel_time (distance) and thus current_vehicle_time
                        vehicle.time_driven += travel_time
                        current_vehicle_time += travel_time

                        if self.current_time >= request.time_window_start and self.current_time <= request.time_window_end:
                            # Within time window
                            if request_id == 0:
                                vehicle.current_status = Status.DONE
                                vehicle.is_active = False
                            else:
                                # Start service
                                service_time = request.service_time
                                if current_vehicle_time >= request.time_window_start:
                                    service_end_time = current_vehicle_time + service_time
                                else:
                                    service_end_time = self.current_time + service_time

                                self.vehicle_service_time[vehicle.id] = {
                                    "request_id": request_id,
                                    "service_end_time": service_end_time
                                }
                                vehicle.time_served += service_time
                                vehicle.current_status = Status.SERVICE

                        elif self.current_time < request.time_window_start:
                            # Too early - wait
                            self.vehicle_to_request[vehicle.id] = {"vehicle_id": vehicle.id, "request_id": request_id}
                            self.request_to_vehicle[request_id] = {"vehicle_id": vehicle.id, "request_id": request_id}
                            vehicle.current_status = Status.WAITING

                        else:
                            # Too late - missed request
                            vehicle.current_status = Status.IDLE
                            if request_id not in self.missed_requests and request_id != 0:
                                self.missed_requests.append(request_id)
                                request.is_active = False
                                request.is_missed = True
                                print(f"In timestep {self.current_time} you've missed requests: [{request_id}]")
                    else:
                        # Store trip information
                        self.vehicle_trip_info[vehicle.id] = {
                            "start_x": vehicle.x,
                            "start_y": vehicle.y,
                            "end_x": customer.x,
                            "end_y": customer.y,
                            "start_time": current_vehicle_time,
                            "travel_time": travel_time
                        }

                        # Set vehicle coordinates to nan during travel
                        vehicle.x = float('nan')
                        vehicle.y = float('nan')

                        # Update status and mappings
                        vehicle.current_status = Status.DRIVING
                        vehicle.current_customer = None

                        self.vehicle_to_request[vehicle.id] = {"vehicle_id": vehicle.id, "request_id": request_id}
                        self.request_to_vehicle[request_id] = {"vehicle_id": vehicle.id, "request_id": request_id}

                        # Store arrival information
                        arrival_time = current_vehicle_time + travel_time
                        self.vehicle_arrival_time[vehicle.id] = {
                            "request_id": request_id,
                            "arrival_time": arrival_time
                        }

                        # Add travel time
                        vehicle.time_driven += travel_time

                else:
                    if vehicle.is_active:
                        vehicle.time_waited += 1

            elif vehicle.current_status == Status.DRIVING:
                # Check if arrived
                arrival_info = self.vehicle_arrival_time[vehicle.id]
                arrival_time = arrival_info["arrival_time"]

                if self.current_time >= arrival_time:
                    # Vehicle has arrived
                    request_id = self.vehicle_to_request[vehicle.id]["request_id"]

                    if request_id == 0:
                        request = self.problem.depot
                    else:
                        request = self.current_requests[request_id]

                    # Set vehicle position to destination
                    trip_info = self.vehicle_trip_info[vehicle.id]
                    vehicle.x = trip_info["end_x"]
                    vehicle.y = trip_info["end_y"]
                    vehicle.current_customer = request.customer

                    # Check time window
                    if self.current_time >= request.time_window_start and self.current_time <= request.time_window_end:
                        # Within time window
                        if request_id == 0:
                            vehicle.current_status = Status.DONE
                            vehicle.is_active = False
                        else:
                            # Start service
                            service_time = request.service_time
                            if current_vehicle_time >= request.time_window_start:
                                service_end_time = current_vehicle_time + service_time
                            else:
                                service_end_time = self.current_time + service_time

                            self.vehicle_service_time[vehicle.id] = {
                                "request_id": request_id,
                                "service_end_time": service_end_time
                            }
                            vehicle.time_served += service_time
                            vehicle.current_status = Status.SERVICE

                    elif self.current_time < request.time_window_start:
                        # Too early - wait
                        vehicle.current_status = Status.WAITING

                    else:
                        # Too late - missed request
                        vehicle.current_status = Status.IDLE
                        if request_id not in self.missed_requests and request_id != 0:
                            self.missed_requests.append(request_id)
                            request.is_active = False
                            request.is_missed = True
                            print(f"In timestep {self.current_time} you've missed requests: [{request_id}]")

            elif vehicle.current_status == Status.WAITING:
                # Check if can start service
                vehicle.time_waited += 1.0

                request_id = self.vehicle_to_request[vehicle.id]["request_id"]
                request = self.current_requests[request_id]

                if self.current_time >= request.time_window_start and self.current_time <= request.time_window_end:
                    # Add vehicle_waiting time if self.current_time > current_vehicle_time after waiting 1 time unit
                    v_time = self.get_vehicle_time(vehicle)
                    time_to_add = self.current_time - v_time if self.current_time >= v_time else v_time
                    vehicle.time_waited += time_to_add

                    # Can start service
                    service_time = request.service_time
                    self.vehicle_service_time[vehicle.id] = {
                        "request_id": request_id,
                        "service_end_time": self.current_time + service_time
                    }
                    vehicle.time_served += service_time
                    vehicle.current_status = Status.SERVICE

            elif vehicle.current_status == Status.SERVICE:
                # Check if service completed
                service_info = self.vehicle_service_time[vehicle.id]
                service_end_time = service_info["service_end_time"]

                if self.current_time >= service_end_time:
                    # Service completed
                    request_id = service_info["request_id"]
                    vehicle.done_customers.append(self.problem.requests[request_id].customer)
                    if request_id != 0:
                        vehicle.current_status = Status.IDLE
                        self.finished_requests.append(request_id)
                        request = self.problem.requests[request_id]
                        request.is_active = False
                        request.is_done = True
                        # print(f"Request #{request.id} delivered at {self.current_time}.")

                        # Reduce capacity
                        vehicle.capacity -= request.demand
                    else:
                        vehicle.current_status = Status.IDLE

            elif vehicle.current_status == Status.DONE:
                # Vehicle is done - no action needed
                pass

        # Check for missed requests
        missed_this_timestep = []
        for request in self.problem.requests.values():
            done_deadline = request.time_window_end + request.service_time
            if (
                    done_deadline < self.current_time or done_deadline > self.problem.max_time) and not request.is_done and not request.is_missed:
                if request.id and request.is_active:
                    missed_this_timestep.append(request.id)
                    self.missed_requests.append(request.id)
                    request.is_active = False
                    request.is_missed = True

        if len(missed_this_timestep) > 0:
            print(f"In timestep {self.current_time} you've missed requests: {missed_this_timestep}")

    def conditional_round_down(self, x):
        frac = x - math.floor(x)
        if frac < 0.5:
            return math.floor(x)
        return x