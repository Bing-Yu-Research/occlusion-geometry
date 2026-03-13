"""
Analytical occlusion判定 for frustums (truncated pyramids/prisms).

For a frustum, complete occlusion is equivalent to all vertices being inside
the shadow cone, plus a depth check.
"""
import numpy as np
from typing import Union, Tuple


def is_frustum_occluded(
    observer: Union[np.ndarray, 'Point'],
    sphere: Union['Sphere', Tuple[np.ndarray, float]],
    frustum: Union['Frustum', dict],
    return_details: bool = False
) -> Union[bool, Tuple[bool, dict]]:
    """
    Check if a frustum is fully occluded by a sphere from an observer's viewpoint.
    
    For a convex polyhedron like a frustum, complete occlusion ⟺ all vertices
    are inside the shadow cone.
    
    Args:
        observer: 3D coordinates of observer or Point object
        sphere: Sphere object or (center, radius) tuple
        frustum: Frustum object or dict with keys (bottom_center, top_center, 
                 bottom_radius, top_radius, n_sides)
        return_details: If True, return additional information
        
    Returns:
        If return_details=False: Boolean indicating if frustum is fully occluded
        If return_details=True: Tuple of (is_occluded, details_dict)
    """
    from ..primitives.point import Point
    from ..primitives.sphere import Sphere
    from ..primitives.frustum import Frustum
    from ..transforms.frame import create_aligned_frame
    from ..core.containment import is_point_in_cone, depth_check
    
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
    
    if isinstance(frustum, Frustum):
        vertices = frustum.get_vertices()
    else:
        # Construct frustum from dict
        temp_frustum = Frustum(
            frustum['bottom_center'],
            frustum['top_center'],
            frustum['bottom_radius'],
            frustum['top_radius'],
            frustum['n_sides']
        )
        vertices = temp_frustum.get_vertices()
    
    # Create frame transformer
    transformer = create_aligned_frame(observer_pos, sphere_center)
    
    # Transform to aligned frame
    sphere_center_aligned = transformer.world_to_aligned(sphere_center)
    vertices_aligned = transformer.world_to_aligned(vertices)
    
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
    cone_axis = np.array([0.0, 0.0, -1.0])
    cone_apex = np.array([0.0, 0.0, 0.0])
    
    # Check all vertices are inside cone
    vertices_inside = True
    min_cos_angle = float('inf')
    
    for vertex in vertices_aligned:
        in_cone = is_point_in_cone(vertex, cone_apex, cone_axis, cos_half_angle)
        if not in_cone:
            vertices_inside = False
            break
        # Compute actual cos angle for details
        vec = vertex - cone_apex
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            actual_cos = np.dot(vec, cone_axis) / norm
            min_cos_angle = min(min_cos_angle, actual_cos)
    
    # Depth check
    depth_ok = depth_check(cone_apex, sphere_center_aligned, vertices_aligned)
    
    is_occluded = bool(vertices_inside and depth_ok)
    
    if return_details:
        details = {
            'vertices_inside': vertices_inside,
            'depth_ok': depth_ok,
            'min_cos_angle': min_cos_angle,
            'cone_cos_half_angle': cos_half_angle,
            'n_vertices': len(vertices),
        }
        return is_occluded, details
    
    return is_occluded
