"""
Analytical occlusion判定 for generic convex bodies.

For a generic convex body defined by vertices or support function,
complete occlusion is determined by checking all vertices or using
the support function to find extreme points.
"""
import numpy as np
from typing import Union, Tuple, Optional, Callable


def is_convex_body_occluded(
    observer: Union[np.ndarray, 'Point'],
    sphere: Union['Sphere', Tuple[np.ndarray, float]],
    convex_body: Union['ConvexBody', dict, np.ndarray],
    support_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    return_details: bool = False
) -> Union[bool, Tuple[bool, dict]]:
    """
    Check if a convex body is fully occluded by a sphere from an observer's viewpoint.
    
    For a convex body, complete occlusion can be checked by:
    1. If vertices are available: check all vertices are inside the cone
    2. If only support function is available: sample directions and check support points
    
    Args:
        observer: 3D coordinates of observer or Point object
        sphere: Sphere object or (center, radius) tuple
        convex_body: ConvexBody object, dict with 'vertices', or array of vertices
        support_func: Optional support function (direction -> support point)
        return_details: If True, return additional information
        
    Returns:
        If return_details=False: Boolean indicating if body is fully occluded
        If return_details=True: Tuple of (is_occluded, details_dict)
    """
    from ..primitives.point import Point
    from ..primitives.sphere import Sphere
    from ..primitives.convex_body import ConvexBody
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
    
    # Extract vertices or support function from convex_body
    vertices = None
    body_support_func = None
    
    if isinstance(convex_body, ConvexBody):
        try:
            vertices = convex_body.get_vertices()
        except NotImplementedError:
            body_support_func = convex_body.get_support
    elif isinstance(convex_body, dict):
        if 'vertices' in convex_body:
            vertices = np.asarray(convex_body['vertices'], dtype=float)
        elif 'support_func' in convex_body:
            body_support_func = convex_body['support_func']
    elif isinstance(convex_body, np.ndarray):
        vertices = convex_body
    
    # Use provided support function if available
    if support_func is not None:
        body_support_func = support_func
    
    # Create frame transformer
    transformer = create_aligned_frame(observer_pos, sphere_center)
    
    # Transform to aligned frame
    sphere_center_aligned = transformer.world_to_aligned(sphere_center)
    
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
    
    # Check containment
    if vertices is not None:
        # Transform vertices
        vertices_aligned = transformer.world_to_aligned(vertices)
        
        # Check all vertices
        vertices_inside = True
        min_cos_angle = float('inf')
        
        for vertex in vertices_aligned:
            in_cone = is_point_in_cone(vertex, cone_apex, cone_axis, cos_half_angle)
            if not in_cone:
                vertices_inside = False
                break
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
                'method': 'vertex_enumeration',
            }
            return is_occluded, details
        
        return is_occluded
    
    elif body_support_func is not None:
        # Use support function approach
        # Sample directions and check support points
        # For a convex body to be inside the cone, all support points
        # in directions away from the cone axis must be inside
        
        # Sample directions on a sphere
        n_samples = 32  # Number of direction samples
        phi = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
        theta = np.linspace(0, np.pi, n_samples // 2)
        
        all_inside = True
        min_cos_angle = float('inf')
        
        for t in theta:
            for p in phi:
                # Direction in world frame
                direction_world = np.array([
                    np.sin(t) * np.cos(p),
                    np.sin(t) * np.sin(p),
                    np.cos(t)
                ])
                
                # Get support point
                support_world = body_support_func(direction_world)
                
                # Transform to aligned frame
                support_aligned = transformer.world_to_aligned(support_world)
                
                # Check if support point is inside cone
                in_cone = is_point_in_cone(support_aligned, cone_apex, cone_axis, cos_half_angle)
                if not in_cone:
                    all_inside = False
                    break
                
                vec = support_aligned - cone_apex
                norm = np.linalg.norm(vec)
                if norm > 1e-10:
                    actual_cos = np.dot(vec, cone_axis) / norm
                    min_cos_angle = min(min_cos_angle, actual_cos)
            
            if not all_inside:
                break
        
        # For depth check, we need to sample some points
        # Use support points in directions toward the sphere
        sample_directions = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 0.0, -1.0]),
        ]
        sample_points = np.array([body_support_func(d) for d in sample_directions])
        sample_points_aligned = transformer.world_to_aligned(sample_points)
        depth_ok = depth_check(cone_apex, sphere_center_aligned, sample_points_aligned)
        
        is_occluded = bool(all_inside and depth_ok)
        
        if return_details:
            details = {
                'all_inside': all_inside,
                'depth_ok': depth_ok,
                'min_cos_angle': min_cos_angle,
                'cone_cos_half_angle': cos_half_angle,
                'n_samples': n_samples * (n_samples // 2),
                'method': 'support_function',
            }
            return is_occluded, details
        
        return is_occluded
    
    else:
        raise ValueError("Convex body must have vertices or support function")
