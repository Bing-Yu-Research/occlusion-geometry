"""
Unified API for occlusion-geometry library.

This module provides a single entry point `is_fully_occluded` that automatically
dispatches to the appropriate analytical method based on the type of the
occluded body.
"""
import numpy as np
from typing import Union, Tuple, Any


def is_fully_occluded(
    observer: Union[np.ndarray, 'Point'],
    sphere: Union['Sphere', Tuple[np.ndarray, float]],
    body: Any,
    return_details: bool = False
) -> Union[bool, Tuple[bool, dict]]:
    """
    Check if a body is fully occluded by a sphere from an observer's viewpoint.
    
    This is the main entry point for the occlusion-geometry library. It automatically
dispatches to the appropriate analytical method based on the type of `body`.
    
    Supported body types:
    - Cylinder: Exact analytical判定 using quartic equation
    - ConeBody: Exact analytical判定 (apex + base circle)
    - Cuboid: Vertex enumeration
    - Prism: Vertex enumeration
    - Frustum: Vertex enumeration
    - ConvexBody: Vertex enumeration or support function
    - np.ndarray: Treated as vertices of a convex body
    
    Args:
        observer: 3D coordinates of observer or Point object
        sphere: Sphere object or (center, radius) tuple
        body: The occluded body (type determines method)
        return_details: If True, return additional information
        
    Returns:
        If return_details=False: Boolean indicating if body is fully occluded
        If return_details=True: Tuple of (is_occluded, details_dict)
        
    Raises:
        TypeError: If body type is not supported
        ValueError: If inputs are invalid
        
    Examples:
        >>> from occlusion_geometry import Point, Sphere, Cylinder
        >>> observer = Point([0, 0, 0])
        >>> sphere = Sphere([0, 0, -10], 5)
        >>> cylinder = Cylinder([0, 0, -15], [0, 0, 1], 2, 5)
        >>> is_fully_occluded(observer, sphere, cylinder)
        True
    """
    from .primitives.point import Point
    from .primitives.sphere import Sphere
    from .primitives.cylinder import Cylinder
    from .primitives.cone_body import ConeBody
    from .primitives.cuboid import Cuboid
    from .primitives.prism import Prism
    from .primitives.frustum import Frustum
    from .primitives.convex_body import ConvexBody
    
    from .analytic.cylinder_occlusion import is_cylinder_occluded
    from .analytic.cone_body_occlusion import is_cone_body_occluded
    from .analytic.cuboid_occlusion import is_cuboid_occluded
    from .analytic.prism_occlusion import is_prism_occluded
    from .analytic.frustum_occlusion import is_frustum_occluded
    from .analytic.convex_body_occlusion import is_convex_body_occluded
    
    # Dispatch based on body type
    if isinstance(body, Cylinder):
        return is_cylinder_occluded(observer, sphere, body, return_details)
    
    elif isinstance(body, ConeBody):
        return is_cone_body_occluded(observer, sphere, body, return_details)
    
    elif isinstance(body, Cuboid):
        return is_cuboid_occluded(observer, sphere, body, return_details)
    
    elif isinstance(body, Prism):
        return is_prism_occluded(observer, sphere, body, return_details)
    
    elif isinstance(body, Frustum):
        return is_frustum_occluded(observer, sphere, body, return_details)
    
    elif isinstance(body, ConvexBody):
        return is_convex_body_occluded(observer, sphere, body, None, return_details)
    
    elif isinstance(body, np.ndarray):
        # Treat as vertices
        return is_convex_body_occluded(observer, sphere, body, None, return_details)
    
    elif isinstance(body, dict):
        # Infer type from dict keys
        if 'radius' in body and 'height' in body and 'axis' in body:
            # Could be cylinder or prism
            if 'n_sides' in body:
                return is_prism_occluded(observer, sphere, body, return_details)
            else:
                return is_cylinder_occluded(observer, sphere, body, return_details)
        elif 'apex' in body and 'base_center' in body:
            return is_cone_body_occluded(observer, sphere, body, return_details)
        elif 'dimensions' in body and 'axes' in body:
            return is_cuboid_occluded(observer, sphere, body, return_details)
        elif 'bottom_center' in body and 'top_center' in body:
            return is_frustum_occluded(observer, sphere, body, return_details)
        elif 'vertices' in body:
            return is_convex_body_occluded(observer, sphere, body, None, return_details)
        else:
            raise TypeError(f"Cannot infer body type from dict keys: {body.keys()}")
    
    else:
        raise TypeError(f"Unsupported body type: {type(body).__name__}")


def batch_check(
    observer: Union[np.ndarray, 'Point'],
    sphere: Union['Sphere', Tuple[np.ndarray, float]],
    bodies: list,
    return_details: bool = False
) -> list:
    """
    Check occlusion for multiple bodies.
    
    Args:
        observer: 3D coordinates of observer
        sphere: Sphere or (center, radius)
        bodies: List of bodies to check
        return_details: If True, return details for each body
        
    Returns:
        List of results (booleans or tuples)
    """
    return [is_fully_occluded(observer, sphere, body, return_details) for body in bodies]


# Convenience aliases
is_occluded = is_fully_occluded
is_body_occluded = is_fully_occluded
