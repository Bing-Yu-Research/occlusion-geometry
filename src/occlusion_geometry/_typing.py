"""
Type definitions for occlusion-geometry library.
"""
from typing import Union, Tuple, Protocol
import numpy as np

# Array types
ArrayLike = Union[np.ndarray, list, tuple]
Vector3D = Union[np.ndarray, Tuple[float, float, float]]

# Numeric types
FloatOrArray = Union[float, np.ndarray]


class ConvexBodyProtocol(Protocol):
    """Protocol for convex body objects."""
    
    def get_vertices(self) -> np.ndarray:
        """Return vertices of the convex body."""
        ...
    
    def get_support(self, direction: np.ndarray) -> np.ndarray:
        """Return support point in given direction."""
        ...
