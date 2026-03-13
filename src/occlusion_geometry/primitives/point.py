"""
Point (point observer A) primitive.
"""
import numpy as np
from typing import Union, Tuple


class Point:
    """
    A point in 3D space, representing the observer position.
    
    Attributes:
        position: 3D coordinates of the point
    """
    
    def __init__(self, position: Union[np.ndarray, Tuple[float, float, float], list]):
        """
        Initialize a point.
        
        Args:
            position: 3D coordinates (x, y, z)
        """
        self.position = np.asarray(position, dtype=float).flatten()
        if self.position.shape != (3,):
            raise ValueError(f"Position must be 3D, got shape {self.position.shape}")
    
    def __repr__(self) -> str:
        return f"Point({self.position})"
    
    def __array__(self) -> np.ndarray:
        """Allow numpy to treat this as an array."""
        return self.position
    
    @property
    def x(self) -> float:
        return float(self.position[0])
    
    @property
    def y(self) -> float:
        return float(self.position[1])
    
    @property
    def z(self) -> float:
        return float(self.position[2])
