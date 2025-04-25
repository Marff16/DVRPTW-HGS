import numpy as np
import math
import copy
import os
import matplotlib.pyplot as plt

from src.algorithm.baseline import Baseline
from src.algorithm.PyVRP import PyVRP
from src.algorithm.MACS_VRPTW import MACSVRPTW

from src.problem.problem import Problem
from src.problem.vehicle import Status


class DVRPTW_Env:
    def __init__(self, problem:Problem, policy_version, seed=42, render=False, render_mode="video"):
        self.problem = problem
        if policy_version == 0:
            self.policy = Baseline(self.problem, seed)
        elif policy_version == 1:
            self.policy = PyVRP(self.problem, seed)
        else:
            self.policy = MACSVRPTW(self.problem, seed)
        self.seed = seed

        self.current_time = 0
        self.current_vehicles = self.problem.vehicles
        self.current_requests = self.problem.requests
        self.current_travel_times = self.problem.distance_matrix

        self.vehicle_to_request = {}
        self.request_to_vehicle = {}

        self.vehicle_service_time =  {}
        self.vehicle_arrival_time = {}

        self.vehicle_movement = {}

        self.finished_requests = []
        self.missed_requests = []

        self.render_on = render
        self.render_mode = render_mode # human or video
        self.travel_history = {v_id: [0] for v_id in self.current_vehicles.keys()} if render else None
        self.frame_counter = 0 if render else None

        if self.render_on:
            self.render()


    def reset(self):
        self.current_time = 0

    def step(self, obs):
        self.problem = obs["problem"]
        obs["vehicle_arrival_time"] = self.vehicle_arrival_time
        obs["vehicle_service_time"] = self.vehicle_service_time
        infos = {}

        # Get the action and the changes
        actions = self.policy.get_action(obs)

        # Update the travel_history -> nice to have for rendering
        if self.render_on:
            for index, action in enumerate(actions):
                if action is not None:
                    self.travel_history[index].append(action)


        # update vehicles position, request status, ...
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
        # for x, y, label in zip(x_coord_req, y_coord_req, labels_req):
        #     plt.text(x + 0.5, y + 0.5, label, fontsize=9)

        # Plot depot
        depot_x = self.problem.depot.customer.x
        depot_y = self.problem.depot.customer.y
        plt.scatter(depot_x, depot_y, color='red', marker='D', s=100, label='Depot')
        # plt.text(depot_x + 0.5, depot_y + 0.5, "Depot", fontsize=10, color='red')

        plt.plot([], [], marker='_', color='blue', label='Route')
        for route in self.travel_history.values():
            if route:
                # Extract x and y coordinates from the requests
                x_coords = [self.problem.requests[req_id].customer.x if req_id != 0 else self.problem.depot.customer.x for req_id in route]
                y_coords = [self.problem.requests[req_id].customer.y if req_id != 0 else self.problem.depot.customer.y for req_id in route]
                # Plotting the points and connecting them with a blue line
                plt.plot(x_coords, y_coords, marker='_', color='blue')

        plt.title(f"Location of Customer Requests and Depot at t = {self.current_time}", fontsize=15)
        plt.xlabel("X Coordinate", fontsize=15)
        tick_limit = math.ceil(self.problem.max_x/100)*100
        plt.xlim(0, tick_limit)
        plt.xticks(ticks=np.arange(0, tick_limit+1, step=tick_limit/10), fontsize=12)
        plt.ylabel("Y Coordinate", fontsize=15)
        plt.ylim(0, tick_limit)
        plt.yticks(ticks=np.arange(0, tick_limit+1, step=tick_limit/10), fontsize=12)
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
        self.current_time += 1
        # First check all vehicles and their status
        for vehicle in self.current_vehicles.values():
            current_vehicle_time = vehicle.timestamp_deployed + vehicle.time_waited + vehicle.time_driven + vehicle.time_served
            if vehicle.current_status == Status.IDLE:
                # Those are vehicle that are just standing around and could visit a customer
                # Check if there is an action for that vehicle
                request_id = actions[vehicle.id]
                if request_id is not None:
                    # Set the Status to drive now and update the location
                    if not vehicle.is_active:
                        vehicle.is_active = True
                        vehicle.was_used = True
                        vehicle.timestamp_deployed = float(self.current_time)-1
                    vehicle.current_status = Status.DRIVING

                    if request_id == 0:
                        request = self.problem.depot
                        customer = request.customer
                    else:
                        request = self.problem.requests[request_id]
                        customer = request.customer


                    # Write the request into the vehicle_to_request dict
                    self.vehicle_to_request[vehicle.id] = {"vehicle_id": vehicle.id, "request_id": request_id}
                    self.request_to_vehicle[request_id] = {"vehicle_id": vehicle.id, "request_id": request_id}

                    # Write the time into a dict
                    time_float = math.sqrt((vehicle.x - customer.x) ** 2 + (vehicle.y - customer.y) ** 2)
                    time = math.ceil(time_float)
                    self.vehicle_arrival_time[vehicle.id] = {"request_id": request_id, "time_left": time_float-1, "time_of_arrival": math.ceil(current_vehicle_time + time_float)}

                    self.vehicle_movement[vehicle.id] = {"dx": (customer.x - vehicle.x)/time, "dy": (customer.y - vehicle.y)/time}


                    # Update the coordinates
                    # Here we need to consider the possibilty that we could be starting at a float time -> after serving a customer we loose the time until the next time_step -> we will call that alpha
                    alpha = 1 - (current_vehicle_time - int(current_vehicle_time))
                    if alpha != 1:
                        if time == 1:
                            vehicle.x = customer.x
                            vehicle.y = customer.y

                            if self.current_time >= request.time_window_start and self.current_time <= request.time_window_end:

                                service_time = request.service_time
                                # Special case where after we go into IDLE we directly reach the next destination
                                # Amount of time we already served
                                diff = math.ceil(current_vehicle_time) - current_vehicle_time
                                self.vehicle_service_time[vehicle.id] = {"request_id": request_id,
                                                                         "service_time_left": service_time - diff,
                                                                         "time_of_completion": math.ceil(
                                                                             current_vehicle_time + service_time)}
                                vehicle.time_served += service_time
                                vehicle.current_status = Status.SERVICE

                            # We have reached the request too early
                            elif current_vehicle_time < request.time_window_start:
                                # Go into WAITING Status - add to the waiting time
                                if current_vehicle_time - int(current_vehicle_time) > 0:
                                    vehicle.time_waited += 1 - (current_vehicle_time - int(current_vehicle_time))
                                vehicle.current_status = Status.WAITING

                            else:
                                # We missed a request and will go back into IDLE Status
                                vehicle.current_status = Status.IDLE
                        else:
                            # we have a float time
                            vehicle.x = vehicle.x + (1+alpha)*self.vehicle_movement[vehicle.id]["dx"]
                            vehicle.y = vehicle.y + (1+alpha)*self.vehicle_movement[vehicle.id]["dy"]

                            # We need to update the vehicle movement so we will reach the next customer at a discrete time
                            self.vehicle_movement[vehicle.id] = {"dx": (customer.x - vehicle.x) / (time-1),
                                                                 "dy": (customer.y - vehicle.y) / (time-1)}

                    else:
                        if time == 1:
                            vehicle.x = customer.x
                            vehicle.y = customer.y

                            service_time = request.service_time
                            # Special case where after we go into IDLE we directly reach the next destination
                            if self.current_time >= request.time_window_start and self.current_time <= request.time_window_end:
                                self.vehicle_service_time[vehicle.id] = {"request_id": request_id,
                                                                         "service_time_left": service_time,
                                                                         "time_of_completion": math.ceil(
                                                                             current_vehicle_time + service_time)}
                                vehicle.time_served += service_time
                                vehicle.current_status = Status.SERVICE

                            # We have reached the request too early
                            elif current_vehicle_time < request.time_window_start:
                                # Go into WAITING Status - add to the waiting time
                                if current_vehicle_time - int(current_vehicle_time) > 0:
                                    vehicle.time_waited += 1 - (current_vehicle_time - int(current_vehicle_time))
                                vehicle.current_status = Status.WAITING

                            else:
                                # We missed a request and will go back into IDLE Status
                                vehicle.current_status = Status.IDLE

                        else:
                            vehicle.x = vehicle.x + self.vehicle_movement[vehicle.id]["dx"]
                            vehicle.y = vehicle.y + self.vehicle_movement[vehicle.id]["dy"]

                    # Add the time_driven already to the vehicle since we don't allow vehicles to turn around - dont round because we dont actually drive int times
                    vehicle.time_driven += time_float

            elif vehicle.current_status == Status.DRIVING:
                # Decrement the time_left by 1
                self.vehicle_arrival_time[vehicle.id]["time_left"] -= 1

                # Get the request the vehicle is driving towards
                request_id = self.vehicle_to_request[vehicle.id]["request_id"]
                if request_id == 0:
                    request = self.problem.depot
                else:
                    request = self.current_requests[self.vehicle_to_request[vehicle.id]["request_id"]]


                # Check whether we've reached the location
                if self.vehicle_arrival_time[vehicle.id]["time_of_arrival"] == self.current_time:
                    # We have reached the location

                    # Check whether we are still within the time window - use the exact arrival time -> else we could face some issues regarding missing time lines
                    if self.current_time >= request.time_window_start and self.current_time <= request.time_window_end:
                        # We will reach the request in time and can go into SERVICE Status unless we returned to the depot

                        if request_id == 0:
                            vehicle.current_status = Status.DONE
                            vehicle.is_active = False

                        service_time = request.service_time
                        diff = self.current_time - current_vehicle_time
                        self.vehicle_service_time[vehicle.id] = {"request_id": request_id, "service_time_left": service_time - diff, "time_of_completion": math.ceil(current_vehicle_time + service_time)}
                        vehicle.time_served += service_time
                        vehicle.current_status = Status.SERVICE

                    # We have reached the request too early
                    elif current_vehicle_time < request.time_window_start:
                        # Go into WAITING Status - add to the waiting time
                        if current_vehicle_time - int(current_vehicle_time) > 0:
                            vehicle.time_waited += 1 - (current_vehicle_time - int(current_vehicle_time))
                        vehicle.current_status = Status.WAITING

                    else:
                        # We missed a request and will go back into IDLE Status
                        vehicle.current_status = Status.IDLE

                    # Update the coordinates (we have reached the customer) no matter whether in time or not
                    vehicle.x = request.customer.x
                    vehicle.y = request.customer.y

                else:
                    # We have not reached the location

                    # Update the coordinates
                    vehicle.x = vehicle.x + self.vehicle_movement[vehicle.id]["dx"]
                    vehicle.y = vehicle.y + self.vehicle_movement[vehicle.id]["dy"]

            elif vehicle.current_status == Status.WAITING:
                # Check whether there is a new action or whether we are ready to start the service

                # Amount of time we have to wait till the next time step
                vehicle.time_waited += 1

                if actions[vehicle.id] is not None:
                    # We can't go to another customer while waiting for his time_window to open
                    pass

                else:
                    # Check whether we can go into SERVICE status
                    request = self.current_requests[self.vehicle_to_request[vehicle.id]["request_id"]]
                    request_id = request.id

                    # Check whether we are within the time window after stepping <-> t in [t_start, t_end]
                    if self.current_time >= request.time_window_start and self.current_time <= request.time_window_end:
                        # We will reach the request in time and can go into SERVICE Status

                        service_time = request.service_time
                        self.vehicle_service_time[vehicle.id] = {"request_id": request_id, "service_time_left": service_time, "time_of_completion": math.ceil(current_vehicle_time + service_time)}
                        vehicle.time_served += service_time
                        vehicle.current_status = Status.SERVICE

                    else:
                        pass

            elif vehicle.current_status == Status.SERVICE:
                # Decrement the service_time_left by 1
                self.vehicle_service_time[vehicle.id]["service_time_left"] -= 1

                request_id = self.vehicle_to_request[vehicle.id]["request_id"]
                if request_id == 0:
                    request = self.problem.depot
                else:
                    request = self.problem.requests[request_id]

                # Check whether or not we are done with the service
                if self.vehicle_service_time[vehicle.id]["time_of_completion"] == self.current_time:
                    # We are done with the service and ready for a new order
                    if request_id != 0:
                        vehicle.current_status = Status.IDLE
                        self.finished_requests.append(request_id)
                        request.is_active = False
                        request.is_done = True

                        # Reduce capacity
                        vehicle.capacity -= self.problem.requests[request_id].demand
                    else:
                        vehicle.current_status = Status.IDLE
                        # Could also set the capacity back to original since we are at the depot

                else:
                    # We are not done and just keep doing our service
                    pass

            elif vehicle.current_status == Status.DONE:
                # We won't do anything
                pass

        # Check for cargo that has been missed
        missed_this_episode = []
        for request in self.problem.requests.values():
            done_deadline = request.time_window_end + request.service_time
            if (done_deadline < self.current_time or done_deadline > self.problem.max_time) and not request.is_done:
                if request.id not in self.missed_requests:
                    missed_this_episode.append(request.id)
                    self.missed_requests.append(request.id)
                    request.is_active = False
                    request.is_missed = True
        if len(missed_this_episode) > 0:
            print(f"In timestep {self.current_time} you've missed {len(missed_this_episode)} requests: {[request_id for request_id in missed_this_episode]}")
            pass




