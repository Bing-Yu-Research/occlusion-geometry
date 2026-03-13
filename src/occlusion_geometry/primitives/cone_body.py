"""
Cone body (occluded body B) primitive.
"""
import numpy as np
from typing import Union, Tuple


class ConeBody:
    """
    A cone in 3D space, representing the occluded object.
    
    The cone is defined by its apex, base center, and base radius.
    
    Attributes:
        apex: 3D coordinates of the cone apex (vertex)
        base_center: 3D coordinates of the base center
        base_radius: Radius of the base circle
        height: Height of the cone (computed from apex and base_center)
        axis: Unit vector from apex to base center
    """
    
    def __init__(
        self,
        apex: Union[np.ndarray, Tuple[float, float, float], list],
        base_center: Union[np.ndarray, Tuple[float, float, float], list],
        base_radius: float
    ):
        """
        Initialize a cone.
        
        Args:
            apex: 3D coordinates of the cone apex (vertex)
            base_center: 3D coordinates of the base center
            base_radius: Radius of the base circle (must be positive)
        """
        self.apex = np.asarray(apex, dtype=float).flatten()
        if self.apex.shape != (3,):
            raise ValueError(f"Apex must be 3D, got shape {self.apex.shape}")
        
        self.base_center = np.asarray(base_center, dtype=float).flatten()
        if self.base_center.shape != (3,):
            raise ValueError(f"Base center must be 3D, got shape {self.base_center.shape}")
        
        if base_radius <= 0:
            raise ValueError(f"Base radius must be positive, got {base_radius}")
        self.base_radius = float(base_radius)
        
        # Compute axis and height
        axis_vec = self.base_center - self.apex
        self.height = float(np.linalg.norm(axis_vec))
        if self.height < 1e-10:
            raise ValueError("Apex and base center cannot coincide")
        self.axis = axis_vec / self.height
    
    def __repr__(self) -> str:
        return f"ConeBody(apex={self.apex}, base_center={self.base_center}, base_radius={self.base_radius})"
    
    def get_circle_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get orthonormal basis vectors (u, v) for the base circle.
        
        Returns:
            Tuple of two unit vectors perpendicular to axis and each other.
        """
        # Choose a vector not parallel to axis
        if abs(abs(self.axis[2]) - 1.0) < 1e-10:
            temp = np.array([1.0, 0.0, 0.0])
        else:
            temp = np.array([0.0, 0.0, 1.0])
        
        u = np.cross(temp, self.axis)
        u = u / np.linalg.norm(u)
        
        v = np.cross(self.axis, u)
        v = v / np.linalg.norm(v)
        
        return u, v
    
    def get_base_vertices(self, n_points: int = 16) -> np.ndarray:
        """
        Get sample vertices on the base circle.
        
        Args:
            n_points: Number of points on the base circle
            
        Returns:
            Array of shape (n_points, 3) with vertices on base circle
        """
        u, v = self.get_circle_basis()
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        
        points = self.base_center[:, np.newaxis] + self.base_radius * (
            u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
        )
        return points.T
    
    def get_all_vertices(self, n_points: int = 16) -> np.ndarray:
        """
        Get all vertices: apex and base circle points.
        
        Args:
            n_points: Number of points on the base circle
            
        Returns:
            Array of shape (n_points + 1, 3)
        """
        base_vertices = self.get_base_vertices(n_points)
        return np.vstack([self.apex, base_vertices])
