"""
Prism (occluded body B) primitive.
"""
import numpy as np
from typing import Union, Tuple


class Prism:
    """
    A regular N-sided prism in 3D space, representing the occluded object.
    
    The prism is defined by its center, axis direction, number of sides,
    circumradius, and height.
    
    Attributes:
        center: 3D coordinates of the prism center (midpoint of axis)
        axis: Unit vector along the prism axis
        n_sides: Number of sides (must be >= 3)
        circumradius: Distance from center to vertices of the polygon base
        height: Height of the prism
    """
    
    def __init__(
        self,
        center: Union[np.ndarray, Tuple[float, float, float], list],
        axis: Union[np.ndarray, Tuple[float, float, float], list],
        n_sides: int,
        circumradius: float,
        height: float
    ):
        """
        Initialize a prism.
        
        Args:
            center: 3D coordinates of the prism center
            axis: Direction vector of the prism axis (will be normalized)
            n_sides: Number of sides (must be >= 3)
            circumradius: Distance from center to polygon vertices
            height: Height of the prism
        """
        self.center = np.asarray(center, dtype=float).flatten()
        if self.center.shape != (3,):
            raise ValueError(f"Center must be 3D, got shape {self.center.shape}")
        
        self.axis = np.asarray(axis, dtype=float).flatten()
        if self.axis.shape != (3,):
            raise ValueError(f"Axis must be 3D, got shape {self.axis.shape}")
        
        axis_norm = np.linalg.norm(self.axis)
        if axis_norm < 1e-10:
            raise ValueError("Axis vector cannot be zero")
        self.axis = self.axis / axis_norm
        
        if n_sides < 3:
            raise ValueError(f"Number of sides must be >= 3, got {n_sides}")
        self.n_sides = int(n_sides)
        
        if circumradius <= 0:
            raise ValueError(f"Circumradius must be positive, got {circumradius}")
        self.circumradius = float(circumradius)
        
        if height <= 0:
            raise ValueError(f"Height must be positive, got {height}")
        self.height = float(height)
    
    def __repr__(self) -> str:
        return f"Prism(center={self.center}, axis={self.axis}, n_sides={self.n_sides}, circumradius={self.circumradius}, height={self.height})"
    
    def get_bottom_center(self) -> np.ndarray:
        """Get the center of the bottom polygon face."""
        return self.center - self.axis * (self.height / 2)
    
    def get_top_center(self) -> np.ndarray:
        """Get the center of the top polygon face."""
        return self.center + self.axis * (self.height / 2)
    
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
        Get all 2*N vertices of the prism (N on bottom, N on top).
        
        Returns:
            Array of shape (2*n_sides, 3) with all vertices
        """
        u, v = self.get_polygon_basis()
        bottom_center = self.get_bottom_center()
        top_center = self.get_top_center()
        
        angles = np.linspace(0, 2 * np.pi, self.n_sides, endpoint=False)
        
        # Bottom polygon vertices
        bottom_vertices = bottom_center[:, np.newaxis] + self.circumradius * (
            u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
        )
        
        # Top polygon vertices
        top_vertices = top_center[:, np.newaxis] + self.circumradius * (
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
