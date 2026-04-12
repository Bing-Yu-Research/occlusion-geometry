"""
occlusion-geometry: Exact and efficient occlusion determination for convex geometries under spherical occlusion.


This library provides exact analytical methods for determining if convex
geometric bodies are fully occluded by spherical occluders from a point
observer's viewpoint.

The core insight is that for a convex body B to be fully occluded by a
sphere S from observer A, B must be completely contained within the
"shadow cone" (umbra) formed by A and S.

For cylinders, the library implements the exact quartic equation method
derived in the accompanying paper, which reduces the occlusion problem
to finding roots of a quartic polynomial.

Example:
    >>> from occlusion_geometry import Point, Sphere, Cylinder, is_fully_occluded
    >>> 
    >>> # Define observer, occluder, and occluded body
    >>> observer = Point([0, 0, 0])
    >>> sphere = Sphere([0, 0, -10], 5)
    >>> cylinder = Cylinder([0, 0, -15], [0, 0, 1], 2, 5)
    >>> 
    >>> # Check occlusion
    >>> is_occluded = is_fully_occluded(observer, sphere, cylinder)
    >>> print(f"Cylinder is {'occluded' if is_occluded else 'visible'}")
"""

__version__ = "0.1.1"
__author__ = "Bing-Yu Research Team"

# Core primitives
from .primitives.point import Point
from .primitives.sphere import Sphere
from .primitives.cylinder import Cylinder
from .primitives.cone_body import ConeBody
from .primitives.cuboid import Cuboid
from .primitives.prism import Prism
from .primitives.frustum import Frustum
from .primitives.convex_body import ConvexBody

# Core algorithms
from .core.shadow_cone import ShadowCone, compute_shadow_cone
from .core.quartic_solver import solve_quartic, companion_matrix_roots

# Main API
from .occlusion import is_fully_occluded, batch_check

# Convenience aliases
is_occluded = is_fully_occluded

__all__ = [
    # Version
    "__version__",
    
    # Primitives
    "Point",
    "Sphere",
    "Cylinder",
    "ConeBody",
    "Cuboid",
    "Prism",
    "Frustum",
    "ConvexBody",
    
    # Core algorithms
    "ShadowCone",
    "compute_shadow_cone",
    "solve_quartic",
    "companion_matrix_roots",
    
    # Main API
    "is_fully_occluded",
    "is_occluded",
    "batch_check",
]
