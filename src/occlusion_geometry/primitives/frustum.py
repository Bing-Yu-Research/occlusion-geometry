"""
Frustum (truncated pyramid/prism, occluded body B) primitive.
"""
import numpy as np
from typing import Union, Tuple


class Frustum:
    """
    A frustum (truncated pyramid) in 3D space, representing the occluded object.
    
    The frustum is defined by its bottom and top polygon centers, radii,
    and number of sides.
    
    Attributes:
        bottom_center: 3D coordinates of the bottom polygon center
        top_center: 3D coordinates of the top polygon center
        bottom_radius: Circumradius of the bottom polygon
        top_radius: Circumradius of the top polygon
        n_sides: Number of sides of the polygon bases
        axis: Unit vector from bottom to top center
        height: Distance between bottom and top centers
    """
    
    def __init__(
        self,
        bottom_center: Union[np.ndarray, Tuple[float, float, float], list],
        top_center: Union[np.ndarray, Tuple[float, float, float], list],
        bottom_radius: float,
        top_radius: float,
        n_sides: int
    ):
        """
        Initialize a frustum.
        
        Args:
            bottom_center: 3D coordinates of the bottom polygon center
            top_center: 3D coordinates of the top polygon center
            bottom_radius: Circumradius of the bottom polygon (must be positive)
            top_radius: Circumradius of the top polygon (must be positive)
            n_sides: Number of sides (must be >= 3)
        """
        self.bottom_center = np.asarray(bottom_center, dtype=float).flatten()
        if self.bottom_center.shape != (3,):
            raise ValueError(f"Bottom center must be 3D, got shape {self.bottom_center.shape}")
        
        self.top_center = np.asarray(top_center, dtype=float).flatten()
        if self.top_center.shape != (3,):
            raise ValueError(f"Top center must be 3D, got shape {self.top_center.shape}")
        
        if bottom_radius <= 0:
            raise ValueError(f"Bottom radius must be positive, got {bottom_radius}")
        self.bottom_radius = float(bottom_radius)
        
        if top_radius <= 0:
            raise ValueError(f"Top radius must be positive, got {top_radius}")
        self.top_radius = float(top_radius)
        
        if n_sides < 3:
            raise ValueError(f"Number of sides must be >= 3, got {n_sides}")
        self.n_sides = int(n_sides)
        
        # Compute axis and height
        axis_vec = self.top_center - self.bottom_center
        self.height = float(np.linalg.norm(axis_vec))
        if self.height < 1e-10:
            raise ValueError("Bottom and top centers cannot coincide")
        self.axis = axis_vec / self.height
    
    def __repr__(self) -> str:
        return f"Frustum(bottom={self.bottom_center}, top={self.top_center}, bottom_r={self.bottom_radius}, top_r={self.top_radius}, n_sides={self.n_sides})"
    
    def get_polygon_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get orthonormal basis vectors (u, v) for the polygon cross-section.
        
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
    
    def get_vertices(self) -> np.ndarray:
        """
        Get all 2*N vertices of the frustum (N on bottom, N on top).
        
        Returns:
            Array of shape (2*n_sides, 3) with all vertices
        """
        u, v = self.get_polygon_basis()
        
        angles = np.linspace(0, 2 * np.pi, self.n_sides, endpoint=False)
        
        # Bottom polygon vertices
        bottom_vertices = self.bottom_center[:, np.newaxis] + self.bottom_radius * (
            u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
        )
        
        # Top polygon vertices
        top_vertices = self.top_center[:, np.newaxis] + self.top_radius * (
            u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
        )
        
        return np.hstack([bottom_vertices, top_vertices]).T
    
    def get_support(self, direction: np.ndarray) -> np.ndarray:
        """
        Get support point in given direction.
        
        Args:
            direction: Direction vector
            
        Returns:
            Vertex farthest in the given direction
        """
        direction = np.asarray(direction, dtype=float)
        vertices = self.get_vertices()
        dots = vertices @ direction
        return vertices[np.argmax(dots)]
