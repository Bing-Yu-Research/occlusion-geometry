"""
Cuboid (occluded body B) primitive.
"""
import numpy as np
from typing import Union, Tuple


class Cuboid:
    """
    A cuboid (rectangular box) in 3D space, representing the occluded object.
    
    The cuboid is defined by its center, three edge directions, and dimensions.
    
    Attributes:
        center: 3D coordinates of the cuboid center
        axes: 3x3 array of orthonormal edge directions (columns are axes)
        dimensions: Tuple of (width, depth, height) along each axis
    """
    
    def __init__(
        self,
        center: Union[np.ndarray, Tuple[float, float, float], list],
        axes: Union[np.ndarray, list],
        dimensions: Union[np.ndarray, Tuple[float, float, float], list]
    ):
        """
        Initialize a cuboid.
        
        Args:
            center: 3D coordinates of the cuboid center
            axes: 3x3 array where each column is a unit edge direction
            dimensions: Lengths along each axis (must be positive)
        """
        self.center = np.asarray(center, dtype=float).flatten()
        if self.center.shape != (3,):
            raise ValueError(f"Center must be 3D, got shape {self.center.shape}")
        
        self.axes = np.asarray(axes, dtype=float)
        if self.axes.shape != (3, 3):
            raise ValueError(f"Axes must be 3x3, got shape {self.axes.shape}")
        
        # Normalize axes
        for i in range(3):
            norm = np.linalg.norm(self.axes[:, i])
            if norm < 1e-10:
                raise ValueError(f"Axis {i} cannot be zero")
            self.axes[:, i] = self.axes[:, i] / norm
        
        self.dimensions = np.asarray(dimensions, dtype=float).flatten()
        if self.dimensions.shape != (3,):
            raise ValueError(f"Dimensions must be 3D, got shape {self.dimensions.shape}")
        
        if np.any(self.dimensions <= 0):
            raise ValueError(f"All dimensions must be positive, got {self.dimensions}")
    
    def __repr__(self) -> str:
        return f"Cuboid(center={self.center}, axes={self.axes}, dimensions={self.dimensions})"
    
    @classmethod
    def from_center_size(
        cls,
        center: Union[np.ndarray, Tuple[float, float, float], list],
        size: Union[np.ndarray, Tuple[float, float, float], list]
    ) -> 'Cuboid':
        """
        Create an axis-aligned cuboid from center and size.
        
        Args:
            center: 3D coordinates of the cuboid center
            size: (width, height, depth) dimensions
            
        Returns:
            Cuboid instance with identity axes
        """
        axes = np.eye(3)
        return cls(center, axes, size)
    
    def get_vertices(self) -> np.ndarray:
        """
        Get all 8 vertices of the cuboid.
        
        Returns:
            Array of shape (8, 3) with all vertices
        """
        # Half-extents along each axis
        half_extents = self.dimensions / 2
        
        # Generate all combinations of +/- for each axis
        vertices = []
        for i in range(8):
            # Extract signs from binary representation
            sx = 1 if i & 1 else -1
            sy = 1 if i & 2 else -1
            sz = 1 if i & 4 else -1
            
            # Compute vertex position
            vertex = self.center + sx * half_extents[0] * self.axes[:, 0] \
                     + sy * half_extents[1] * self.axes[:, 1] \
                     + sz * half_extents[2] * self.axes[:, 2]
            vertices.append(vertex)
        
        return np.array(vertices)
    
    def get_support(self, direction: np.ndarray) -> np.ndarray:
        """
        Get support point in given direction.
        
        Args:
            direction: Direction vector (need not be normalized)
            
        Returns:
            Vertex farthest in the given direction
        """
        direction = np.asarray(direction, dtype=float)
        vertices = self.get_vertices()
        
        # Find vertex with maximum dot product
        dots = vertices @ direction
        return vertices[np.argmax(dots)]
