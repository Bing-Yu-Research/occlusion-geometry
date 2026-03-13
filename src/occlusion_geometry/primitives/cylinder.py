"""
Cylinder (occluded body B) primitive.
"""
import numpy as np
from typing import Union, Tuple


class Cylinder:
    """
    A cylinder in 3D space, representing the occluded object.
    
    The cylinder is defined by its center, axis direction, radius, and height.
    
    Attributes:
        center: 3D coordinates of the cylinder center (midpoint of axis)
        axis: Unit vector along the cylinder axis
        radius: Radius of the cylinder base
        height: Height of the cylinder
    """
    
    def __init__(
        self,
        center: Union[np.ndarray, Tuple[float, float, float], list],
        axis: Union[np.ndarray, Tuple[float, float, float], list],
        radius: float,
        height: float
    ):
        """
        Initialize a cylinder.
        
        Args:
            center: 3D coordinates of the cylinder center (midpoint of axis)
            axis: Direction vector of the cylinder axis (will be normalized)
            radius: Radius of the cylinder base (must be positive)
            height: Height of the cylinder (must be positive)
        """
        self.center = np.asarray(center, dtype=float).flatten()
        if self.center.shape != (3,):
            raise ValueError(f"Center must be 3D, got shape {self.center.shape}")
        
        self.axis = np.asarray(axis, dtype=float).flatten()
        if self.axis.shape != (3,):
            raise ValueError(f"Axis must be 3D, got shape {self.axis.shape}")
        
        # Normalize axis
        axis_norm = np.linalg.norm(self.axis)
        if axis_norm < 1e-10:
            raise ValueError("Axis vector cannot be zero")
        self.axis = self.axis / axis_norm
        
        if radius <= 0:
            raise ValueError(f"Radius must be positive, got {radius}")
        self.radius = float(radius)
        
        if height <= 0:
            raise ValueError(f"Height must be positive, got {height}")
        self.height = float(height)
    
    def __repr__(self) -> str:
        return f"Cylinder(center={self.center}, axis={self.axis}, radius={self.radius}, height={self.height})"
    
    def get_bottom_center(self) -> np.ndarray:
        """Get the center of the bottom circular face."""
        return self.center - self.axis * (self.height / 2)
    
    def get_top_center(self) -> np.ndarray:
        """Get the center of the top circular face."""
        return self.center + self.axis * (self.height / 2)
    
    def get_circle_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get orthonormal basis vectors (u, v) for the circular cross-section.
        
        Returns:
            Tuple of two unit vectors perpendicular to axis and each other.
        """
        # Choose a vector not parallel to axis
        if abs(abs(self.axis[2]) - 1.0) < 1e-10:
            # Axis is close to z-axis, use x-axis
            temp = np.array([1.0, 0.0, 0.0])
        else:
            # Use z-axis
            temp = np.array([0.0, 0.0, 1.0])
        
        # First basis vector: perpendicular to axis
        u = np.cross(temp, self.axis)
        u = u / np.linalg.norm(u)
        
        # Second basis vector: perpendicular to both axis and u
        v = np.cross(self.axis, u)
        v = v / np.linalg.norm(v)
        
        return u, v
    
    def get_vertices(self, n_points: int = 16) -> np.ndarray:
        """
        Get sample vertices on the cylinder surface.
        
        Args:
            n_points: Number of points per circular edge
            
        Returns:
            Array of shape (2*n_points, 3) with vertices on top and bottom circles
        """
        u, v = self.get_circle_basis()
        bottom_center = self.get_bottom_center()
        top_center = self.get_top_center()
        
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        
        # Bottom circle points
        bottom_points = bottom_center[:, np.newaxis] + self.radius * (
            u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
        )
        
        # Top circle points
        top_points = top_center[:, np.newaxis] + self.radius * (
            u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
        )
        
        return np.hstack([bottom_points, top_points]).T
