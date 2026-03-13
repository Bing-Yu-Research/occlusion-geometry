"""
Analytical occlusion判定 for cone bodies.

For a cone (circular base + apex), we need to check:
1. The cone's apex is inside the shadow cone
2. The cone's base circle is completely inside the shadow cone

The base circle check uses the same quartic method as for cylinders.
"""
import numpy as np
from typing import Union, Tuple


def is_cone_body_occluded(
    observer: Union[np.ndarray, 'Point'],
    sphere: Union['Sphere', Tuple[np.ndarray, float]],
    cone_body: Union['ConeBody', dict],
    return_details: bool = False
) -> Union[bool, Tuple[bool, dict]]:
    """
    Check if a cone body is fully occluded by a sphere from an observer's viewpoint.
    
    For a cone body, complete occlusion requires:
    1. The cone's apex is inside the shadow cone
    2. The cone's base circle is completely inside the shadow cone
    
    Args:
        observer: 3D coordinates of observer or Point object
        sphere: Sphere object or (center, radius) tuple
        cone_body: ConeBody object or dict with keys (apex, base_center, base_radius)
        return_details: If True, return additional information
        
    Returns:
        If return_details=False: Boolean indicating if cone is fully occluded
        If return_details=True: Tuple of (is_occluded, details_dict)
    """
    from ..primitives.point import Point
    from ..primitives.sphere import Sphere
    from ..primitives.cone_body import ConeBody
    from ..transforms.frame import create_aligned_frame
    from ..core.containment import is_point_in_cone, depth_check
    from .cylinder_occlusion import check_circle_in_cone
    
    # Normalize inputs
    if isinstance(observer, Point):
        observer_pos = observer.position
    else:
        observer_pos = np.asarray(observer, dtype=float).flatten()
    
    if isinstance(sphere, Sphere):
        sphere_center = sphere.center
        sphere_radius = sphere.radius
    else:
        sphere_center, sphere_radius = sphere
        sphere_center = np.asarray(sphere_center, dtype=float).flatten()
    
    if isinstance(cone_body, ConeBody):
        cone_apex = cone_body.apex
        base_center = cone_body.base_center
        base_radius = cone_body.base_radius
        axis = cone_body.axis
    else:
        cone_apex = np.asarray(cone_body['apex'], dtype=float).flatten()
        base_center = np.asarray(cone_body['base_center'], dtype=float).flatten()
        base_radius = float(cone_body['base_radius'])
        axis = (base_center - cone_apex)
        axis = axis / np.linalg.norm(axis)
    
    # Create frame transformer
    transformer = create_aligned_frame(observer_pos, sphere_center)
    
    # Transform to aligned frame
    sphere_center_aligned = transformer.world_to_aligned(sphere_center)
    cone_apex_aligned = transformer.world_to_aligned(cone_apex)
    base_center_aligned = transformer.world_to_aligned(base_center)
    axis_aligned = transformer.transform_direction(axis)
    
    # Compute shadow cone parameters
    dist_to_sphere = np.linalg.norm(sphere_center_aligned)
    
    if dist_to_sphere <= sphere_radius:
        if return_details:
            return True, {'reason': 'observer_inside_sphere'}
        return True
    
    sin_half_angle = sphere_radius / dist_to_sphere
    sin_half_angle = min(sin_half_angle, 1.0)
    half_angle = np.arcsin(sin_half_angle)
    cos_half_angle = np.cos(half_angle)
    
    # Cone axis is [0, 0, -1] in aligned frame
    shadow_axis = np.array([0.0, 0.0, -1.0])
    shadow_apex = np.array([0.0, 0.0, 0.0])
    
    # Check 1: Cone apex is inside shadow cone
    apex_inside = is_point_in_cone(cone_apex_aligned, shadow_apex, shadow_axis, cos_half_angle)
    
    # Check 2: Base circle is inside shadow cone
    # Get orthonormal basis for base circle
    if abs(abs(axis_aligned[2]) - 1.0) < 1e-10:
        temp = np.array([1.0, 0.0, 0.0])
    else:
        temp = np.array([0.0, 0.0, 1.0])
    
    u = np.cross(temp, axis_aligned)
    u = u / np.linalg.norm(u)
    v = np.cross(axis_aligned, u)
    v = v / np.linalg.norm(v)
    
    base_inside, base_min_cos = check_circle_in_cone(
        base_center_aligned, base_radius, u, v, cos_half_angle
    )
    
    # Depth check
    all_points = np.vstack([cone_apex_aligned, base_center_aligned[np.newaxis, :]])
    depth_ok = depth_check(shadow_apex, sphere_center_aligned, all_points)
    
    is_occluded = bool(apex_inside and base_inside and depth_ok)
    
    if return_details:
        details = {
            'apex_inside': apex_inside,
            'base_inside': base_inside,
            'depth_ok': depth_ok,
            'base_min_cos': base_min_cos,
            'cone_cos_half_angle': cos_half_angle,
        }
        return is_occluded, details
    
    return is_occluded
