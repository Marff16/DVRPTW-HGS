from enum import Enum
from dataclasses import dataclass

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
    timestamp_deployed: float = 0.0
    time_driven: float = 0.0
    time_served: float = 0.0
    time_waited: float = 0.0
    is_active: bool = False
    was_used: bool = False
