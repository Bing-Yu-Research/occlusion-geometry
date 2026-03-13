"""
Generic convex body (occluded body B) primitive.
"""
import numpy as np
from typing import Union, Optional, Callable


class ConvexBody:
    """
    A generic convex body defined by its vertices or support function.
    
    This class can represent any convex body given either:
    1. A set of vertices (the convex hull is computed)
    2. A support function that returns the farthest point in any direction
    
    Attributes:
        vertices: Array of vertices defining the convex body
        support_func: Optional support function
    """
    
    def __init__(
        self,
        vertices: Optional[np.ndarray] = None,
        support_func: Optional[Callable[[np.ndarray], np.ndarray]] = None
    ):
        """
        Initialize a convex body.
        
        Args:
            vertices: Array of shape (N, 3) with vertices
            support_func: Function that takes a direction and returns support point
            
        Note:
            At least one of vertices or support_func must be provided.
        """
        if vertices is None and support_func is None:
            raise ValueError("At least one of vertices or support_func must be provided")
        
        self._vertices = None
        self._support_func = None
        
        if vertices is not None:
            self._vertices = np.asarray(vertices, dtype=float)
            if self._vertices.ndim != 2 or self._vertices.shape[1] != 3:
                raise ValueError(f"Vertices must be (N, 3), got shape {self._vertices.shape}")
        
        if support_func is not None:
            self._support_func = support_func
    
    def __repr__(self) -> str:
        n_verts = len(self._vertices) if self._vertices is not None else 0
        return f"ConvexBody(n_vertices={n_verts})"
    
    def get_vertices(self) -> np.ndarray:
        """
        Get vertices of the convex body.
        
        Returns:
            Array of shape (N, 3) with vertices
        """
        if self._vertices is not None:
            return self._vertices
        
        # If only support function is provided, we need to sample
        # This is a fallback and may not be efficient
        raise NotImplementedError(
            "Vertex enumeration from support function only is not implemented. "
            "Use get_support() instead."
        )
    
    def get_support(self, direction: np.ndarray) -> np.ndarray:
        """
        Get support point in given direction.
        
        Args:
            direction: Direction vector
            
        Returns:
            Point on the convex body farthest in the given direction
        """
        direction = np.asarray(direction, dtype=float)
        
        if self._support_func is not None:
            return self._support_func(direction)
        
        if self._vertices is not None:
            dots = self._vertices @ direction
            return self._vertices[np.argmax(dots)]
        
        raise RuntimeError("Neither vertices nor support function available")
    
    @classmethod
    def from_vertices(cls, vertices: np.ndarray) -> 'ConvexBody':
        """
        Create a convex body from vertices.
        
        Args:
            vertices: Array of shape (N, 3) with vertices
            
        Returns:
            ConvexBody instance
        """
        return cls(vertices=vertices)
    
    @classmethod
    def from_support_function(cls, support_func: Callable[[np.ndarray], np.ndarray]) -> 'ConvexBody':
        """
        Create a convex body from a support function.
        
        Args:
            support_func: Function that takes a direction and returns support point
            
        Returns:
            ConvexBody instance
        """
        return cls(support_func=support_func)
