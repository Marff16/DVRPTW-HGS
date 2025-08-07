from dataclasses import dataclass
from typing import Dict
import numpy as np

from src.problem.vehicle import Vehicle
from src.problem.request import Request

@dataclass
class Problem:
    name: str
    depot: Request
    vehicles: Dict[int, Vehicle]  # vehicle_id -> Vehicle
    requests: Dict[int, Request]  # request_id -> Request
    distance_matrix: np.ndarray   # 2D array: distance between nodes
    vehicle_capacity: int

    # Infos for plotting and stepping
    max_time: float
    max_x: int
    max_y: int

    def get_vehicle_by_id(self, vehicle_id: int) -> Vehicle:
        return self.vehicles[vehicle_id]

    def get_request_by_id(self, request_id: int) -> Request:
        return self.requests[request_id]

    def add_request(self, request: Request):
        self.requests[request.id] = request

    def distance(self, i, j):
        return self.distance_matrix[i, j]



