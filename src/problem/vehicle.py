from enum import Enum
from dataclasses import dataclass

class Status(Enum):
    IDLE = "idle"
    DRIVING = "driving"
    SERVICE = "service"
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
