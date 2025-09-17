from enum import Enum
from typing import List
from dataclasses import dataclass, field

from src.problem.customer import Customer


class Status(Enum):
    IDLE = "idle"
    DRIVING = "driving"
    SERVICE = "service"
    WAITING = "waiting"
    DONE = "done"
    # ---------------- #
    LOADING = "loading"
    UNLOADING = "unloading"

@dataclass
class Vehicle:
    id: int
    capacity: int
    current_status: Status
    x: float
    y: float
    done_customers: List[Customer] = field(default_factory=list)
    current_customer: Customer = None
    timestamp_deployed: float = 0.0
    ready_time: float = 0.0
    time_driven: float = 0.0
    time_served: float = 0.0
    time_waited: float = 0.0
    is_active: bool = False
    was_used: bool = False
