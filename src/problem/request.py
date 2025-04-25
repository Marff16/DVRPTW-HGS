from dataclasses import dataclass
from src.problem.customer import Customer

@dataclass
class Request:
    """
    Represents a request associated with a customer, including time window and service time.

    Attributes:
        id (int): The id of the request
        customer (Customer): The customer this request is for.
        demand (int): The quantity of the request.
        time_window_start (float): Earliest time the service can begin.
        time_window_end (float): Latest time the service can begin.
        service_time (float): Duration of the service at the customer location.
        is_active (bool): Whether the request is currently active in the dynamic problem.
    """
    id: int
    customer: Customer
    demand: int
    time_window_start: float
    time_window_end: float
    service_time: float
    available_time: float
    is_active: bool = False
    is_done: bool = False
    is_missed: bool = False

