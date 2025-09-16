import os
import numpy as np

from src.problem.request import Request
from src.problem.problem import Problem
from src.problem.vehicle import Vehicle
from src.problem.vehicle import Status
from src.problem.customer import Customer


def find_file(root_dir, filename):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None


def calculate_distances(requests_dict):
    # Combine keys and customers for indexing
    keys = list(requests_dict.keys())
    num_customers = len(keys)

    # Initialize empty distance matrix
    distance_matrix = np.zeros((num_customers, num_customers))

    for i in range(num_customers):
        req_i = requests_dict[keys[i]]
        x1, y1 = req_i.customer.x, req_i.customer.y

        for j in range(num_customers):
            req_j = requests_dict[keys[j]]
            x2, y2 = req_j.customer.x, req_j.customer.y

            # Euclidean distance
            dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            distance_matrix[i][j] = dist

    return np.round(distance_matrix, 3)


def parse_vrptw_txt(instance_name: str, is_experiment: bool = False) -> Problem:
    current_path = os.getcwd()

    if is_experiment:
        current_path = os.path.abspath(os.path.join(current_path, ".."))
    root_dir = os.path.join(current_path, "instances")

    root_dir = find_file(root_dir, instance_name)
    if root_dir is None:
        raise Exception(f"Couldn't find any file named: {instance_name}")

    with open(root_dir, 'r') as file:
        lines = file.readlines()

    # Extract problem name (assumes it's in the filename or first line)
    name = lines[0].strip()

    # Skip to vehicle capacity line
    vehicle_line = next(i for i, line in enumerate(lines) if "VEHICLE" in line)
    vehicle_data = lines[vehicle_line + 2].split()
    vehicle_number = int(vehicle_data[0])
    vehicle_capacity = int(vehicle_data[1])

    # Skip to customer section
    customer_line = next(i for i, line in enumerate(lines) if "CUSTOMER" in line)
    customer_data_start = customer_line + 3

    requests_dict = {}
    for i, line in enumerate(lines[customer_data_start:]):
        if not line.strip():
            continue
        parts = line.split()
        cust_id = int(parts[0])
        x = int(parts[1])
        y = int(parts[2])
        demand = int(parts[3])
        ready_time = int(parts[4])
        due_date = int(parts[5])
        service_time = int(parts[6])
        try:
            available_time = int(parts[7])
        except:
            available_time = None
        cus = Customer(cust_id, x, y)
        req = Request(
            id = i,
            customer = cus,
            demand=demand,
            time_window_start=ready_time,
            time_window_end=due_date,
            service_time=service_time,
            available_time=available_time
        )
        requests_dict[i] = req

    # Calculate the distance matrix
    distance_matrix = calculate_distances(requests_dict)

    # First customer is the depot
    depot_request = requests_dict[0]
    max_time = depot_request.time_window_end
    depot = depot_request.customer

    # Caluclate max x and y values -> used for plotting
    max_x = max(req.customer.x for req in requests_dict.values())
    max_y = max(req.customer.y for req in requests_dict.values())

    del requests_dict[0]

    vehicle_dict = {}
    for i in range(vehicle_number):
        vehicle_dict[i] = Vehicle(i, vehicle_capacity, Status.IDLE, depot.x, depot.y)

    sorted_requests_dict = dict(
        sorted(requests_dict.items(), key=lambda item: item[1].time_window_start)
    )



    return Problem(
        name=name,
        depot=depot_request,
        requests=sorted_requests_dict,
        vehicles=vehicle_dict,
        distance_matrix=distance_matrix,
        vehicle_capacity=vehicle_capacity,
        max_time=max_time,
        max_x=max_x,
        max_y=max_y
    )
