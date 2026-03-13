"""
Sphere (occluder S) primitive.
"""
import numpy as np
from typing import Union, Tuple


class Sphere:
    """
    A sphere in 3D space, representing the occluding object.
    
    Attributes:
        center: 3D coordinates of the sphere center
        radius: Radius of the sphere (must be positive)
    """
    
    def __init__(self, center: Union[np.ndarray, Tuple[float, float, float], list], radius: float):
        """
        Initialize a sphere.
        
        Args:
            center: 3D coordinates of the sphere center (x, y, z)
            radius: Radius of the sphere (must be positive)
        """
        self.center = np.asarray(center, dtype=float).flatten()
        if self.center.shape != (3,):
            raise ValueError(f"Center must be 3D, got shape {self.center.shape}")
        
        if radius <= 0:
            raise ValueError(f"Radius must be positive, got {radius}")
        self.radius = float(radius)
    
    def __repr__(self) -> str:
        return f"Sphere(center={self.center}, radius={self.radius})"
    
    @property
    def cx(self) -> float:
        return float(self.center[0])
    
    @property
    def cy(self) -> float:
        return float(self.center[1])
    
    @property
    def cz(self) -> float:
        return float(self.center[2])
    
    def distance_to(self, point: Union[np.ndarray, 'Point']) -> float:
        """Calculate distance from sphere center to a point."""
        from .point import Point
        if isinstance(point, Point):
            point = point.position
        return float(np.linalg.norm(self.center - np.asarray(point)))
    
    def contains(self, point: Union[np.ndarray, 'Point']) -> bool:
        """Check if a point is inside or on the sphere."""
        from .point import Point
        if isinstance(point, Point):
            point = point.position
        return self.distance_to(point) <= self.radius
