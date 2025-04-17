from dataclasses import dataclass

@dataclass
class Customer:
    """
    Represents a customer in the DVRPTW problem.

    Attributes:
        id (int): Unique identifier of the customer.
        x (float): X-coordinate of the customer's location.
        y (float): Y-coordinate of the customer's location.
    """
    id: int
    x: float
    y: float
