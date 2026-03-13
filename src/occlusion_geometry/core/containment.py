"""
Containment checking for shadow cones.
"""
import numpy as np
from typing import Union


def is_point_in_cone(
    point: np.ndarray,
    cone_apex: np.ndarray,
    cone_axis: np.ndarray,
    cone_cos_half_angle: float,
    tolerance: float = 1e-10
) -> bool:
    """
    Check if a point is inside or on a cone.
    
    A point P is inside the cone if the angle between (P - apex) and axis
    is less than or equal to the half-angle, or equivalently:
        cos(angle) >= cos(half_angle)
    
    Args:
        point: 3D coordinates of the point to check
        cone_apex: 3D coordinates of the cone apex
        cone_axis: Unit vector along the cone axis
        cone_cos_half_angle: Cosine of the cone's half-angle
        tolerance: Numerical tolerance
        
    Returns:
        True if point is inside or on the cone, False otherwise
    """
    point = np.asarray(point, dtype=float).flatten()
    cone_apex = np.asarray(cone_apex, dtype=float).flatten()
    cone_axis = np.asarray(cone_axis, dtype=float).flatten()
    
    # Vector from apex to point
    vec = point - cone_apex
    vec_norm = np.linalg.norm(vec)
    
    # If point is at apex, it's inside
    if vec_norm < tolerance:
        return True
    
    # Compute cosine of angle between vec and axis
    cos_angle = np.dot(vec, cone_axis) / vec_norm
    
    # Point is inside if cos(angle) >= cos(half_angle)
    return cos_angle >= cone_cos_half_angle - tolerance


def check_containment(
    points: np.ndarray,
    cone_apex: np.ndarray,
    cone_axis: np.ndarray,
    cone_half_angle: float,
    tolerance: float = 1e-10
) -> np.ndarray:
    """
    Check containment of multiple points in a cone.
    
    Args:
        points: Array of shape (N, 3) with points to check
        cone_apex: 3D coordinates of the cone apex
        cone_axis: Unit vector along the cone axis
        cone_half_angle: Half-angle of the cone in radians
        tolerance: Numerical tolerance
        
    Returns:
        Boolean array of shape (N,) indicating containment
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Points must be (N, 3), got shape {points.shape}")
    
    cone_apex = np.asarray(cone_apex, dtype=float).flatten()
    cone_axis = np.asarray(cone_axis, dtype=float).flatten()
    
    cone_cos_half_angle = np.cos(cone_half_angle)
    
    # Vector from apex to each point
    vecs = points - cone_apex[np.newaxis, :]
    vec_norms = np.linalg.norm(vecs, axis=1)
    
    # Handle points at apex
    at_apex = vec_norms < tolerance
    
    # Compute cosines
    cos_angles = np.zeros(len(points))
    valid = ~at_apex
    cos_angles[valid] = np.dot(vecs[valid], cone_axis) / vec_norms[valid]
    cos_angles[at_apex] = 1.0  # cos(0) = 1
    
    # Check containment
    return cos_angles >= cone_cos_half_angle - tolerance


def is_sphere_in_cone(
    sphere_center: np.ndarray,
    sphere_radius: float,
    cone_apex: np.ndarray,
    cone_axis: np.ndarray,
    cone_half_angle: float,
    tolerance: float = 1e-10
) -> bool:
    """
    Check if a sphere is completely inside a cone.
    
    A sphere is inside the cone if the farthest point from the cone axis
    is still within the cone.
    
    Args:
        sphere_center: 3D coordinates of the sphere center
        sphere_radius: Radius of the sphere
        cone_apex: 3D coordinates of the cone apex
        cone_axis: Unit vector along the cone axis
        cone_half_angle: Half-angle of the cone in radians
        tolerance: Numerical tolerance
        
    Returns:
        True if sphere is completely inside the cone, False otherwise
    """
    sphere_center = np.asarray(sphere_center, dtype=float).flatten()
    cone_apex = np.asarray(cone_apex, dtype=float).flatten()
    cone_axis = np.asarray(cone_axis, dtype=float).flatten()
    
    # Vector from apex to sphere center
    vec_to_center = sphere_center - cone_apex
    dist_to_center = np.linalg.norm(vec_to_center)
    
    if dist_to_center < tolerance:
        # Sphere center is at apex, check if entire sphere fits
        return sphere_radius <= dist_to_center * np.sin(cone_half_angle)
    
    # Angle to sphere center
    cos_angle_center = np.dot(vec_to_center, cone_axis) / dist_to_center
    angle_center = np.arccos(np.clip(cos_angle_center, -1.0, 1.0))
    
    # Maximum angle to any point on sphere
    # Using law of sines: sin(delta_angle) / r = sin(angle_center) / d
    # where d is distance from apex to sphere center
    # For small spheres: delta_angle ≈ r / d * sin(angle_center)
    
    # More rigorous: the sphere is inside if the cone formed by
    # tangent lines from apex to sphere is within the main cone
    
    # Compute angle to farthest point on sphere
    # This is angle_center + arcsin(r / d) when sphere center is on cone axis
    # In general, we need to check the tangent cone
    
    sin_half_angle = np.sin(cone_half_angle)
    
    # Distance from apex to sphere center projected onto cone axis
    proj_dist = np.dot(vec_to_center, cone_axis)
    
    # Perpendicular distance from sphere center to cone axis
    perp_dist = np.linalg.norm(vec_to_center - proj_dist * cone_axis)
    
    # The sphere is inside if the tangent cone from apex to sphere
    # is contained within the main cone
    # Maximum half-angle of tangent cone
    if proj_dist > sphere_radius:
        # Apex is outside sphere
        tangent_half_angle = np.arcsin(sphere_radius / dist_to_center)
        max_angle = angle_center + tangent_half_angle
        return max_angle <= cone_half_angle + tolerance
    else:
        # Apex is inside or on sphere - sphere cannot be fully contained
        return False


def depth_check(
    observer: np.ndarray,
    sphere_center: np.ndarray,
    body_points: np.ndarray,
    tolerance: float = 1e-10
) -> bool:
    """
    Check if body is on the far side of the sphere from the observer.
    
    This is a necessary condition for occlusion: the body must be
    behind the sphere relative to the observer.
    
    Args:
        observer: 3D coordinates of the observer
        sphere_center: 3D coordinates of the sphere center
        body_points: Array of shape (N, 3) with points on the body
        tolerance: Numerical tolerance
        
    Returns:
        True if all body points are on the far side of the sphere
    """
    observer = np.asarray(observer, dtype=float).flatten()
    sphere_center = np.asarray(sphere_center, dtype=float).flatten()
    body_points = np.asarray(body_points, dtype=float)
    
    if body_points.ndim != 2 or body_points.shape[1] != 3:
        raise ValueError(f"Body points must be (N, 3), got shape {body_points.shape}")
    
    # Vector from observer to sphere center
    vec_to_sphere = sphere_center - observer
    dist_to_sphere_sq = np.dot(vec_to_sphere, vec_to_sphere)
    
    # Check each body point
    for point in body_points:
        vec_to_point = point - observer
        
        # Check if point is on the far side of the sphere
        # This means: dot(vec_to_sphere, vec_to_point) > |vec_to_sphere|^2
        # (the projection of vec_to_point onto vec_to_sphere exceeds |vec_to_sphere|)
        if np.dot(vec_to_sphere, vec_to_point) < dist_to_sphere_sq - tolerance:
            return False
    
    return True
