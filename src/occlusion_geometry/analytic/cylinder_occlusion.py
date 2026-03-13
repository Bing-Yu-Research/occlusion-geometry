"""
Analytical occlusion判定 for cylinders.

Based on the paper's derivation, this module implements the exact analytical
criterion for determining if a cylinder is fully contained within a shadow cone.

The key insight is that for a convex body (cylinder), it's sufficient to check
that both circular edges (top and bottom) are completely inside the cone.

For each circular edge, we find the point with maximum angle to the cone axis
by solving a quartic equation derived via parameterization and Weierstrass substitution.
"""
import numpy as np
from typing import Tuple, Union


def check_circle_in_cone(
    circle_center: np.ndarray,
    circle_radius: float,
    circle_u: np.ndarray,
    circle_v: np.ndarray,
    cone_cos_half_angle: float,
    residual_tolerance: float = 1e-10
) -> Tuple[bool, float]:
    """
    Check if a circle is completely inside a cone with apex at origin and axis along -z.
    
    This is the core function implementing the analytical criterion from the paper.
    
    In the aligned coordinate system:
    - Cone apex is at origin
    - Cone axis is [0, 0, -1]
    - Circle is parameterized as: P(φ) = C + R * (u * cos(φ) + v * sin(φ))
    
    We find the point on the circle with maximum angle to the cone axis by:
    1. Expressing cos(γ) = (P · a) / ||P|| where a = [0, 0, -1]
    2. Finding critical points by solving f'(φ) = 0
    3. This leads to a trigonometric equation converted to a quartic via s = tan(φ/2)
    
    Args:
        circle_center: 3D coordinates of circle center (in aligned frame)
        circle_radius: Radius of the circle
        circle_u: First orthonormal basis vector for circle plane
        circle_v: Second orthonormal basis vector for circle plane
        cone_cos_half_angle: Cosine of cone's half-angle
        residual_tolerance: Tolerance for root verification
        
    Returns:
        Tuple of (is_inside, min_cos_angle)
        - is_inside: True if entire circle is inside cone
        - min_cos_angle: Minimum cos(angle) found (should be >= cone_cos_half_angle)
    """
    # Extract components
    C = np.asarray(circle_center, dtype=float).flatten()
    R = float(circle_radius)
    u = np.asarray(circle_u, dtype=float).flatten()
    v = np.asarray(circle_v, dtype=float).flatten()
    
    # Cone axis in aligned frame is [0, 0, -1]
    a = np.array([0.0, 0.0, -1.0])
    
    # Compute intermediate quantities (Equation 7 in paper)
    # A1 = C · u, A2 = C · v
    A1 = np.dot(C, u)
    A2 = np.dot(C, v)
    
    # B = ||C||^2 + R^2
    B = np.dot(C, C) + R * R
    
    # z-components
    c_z = C[2]
    u_z = u[2]
    v_z = v[2]
    
    # K coefficients from paper's equation (7)
    K1 = 2 * R * A2 * u_z - R * v_z * A1
    K2 = -2 * R * A1 * v_z + R * u_z * A2
    K3 = R * A1 * u_z - R * A2 * v_z
    K4 = B * u_z - c_z * A1
    K5 = -B * v_z + c_z * A2
    
    # Quartic coefficients from paper's equation (8)
    # p4 * s^4 + p3 * s^3 + p2 * s^2 + p1 * s + p0 = 0
    p4 = K2 - K5
    p3 = 2 * (K4 - K3)
    p2 = 4 * K1 - 2 * K2
    p1 = 2 * (K4 + K3)
    p0 = K2 + K5
    
    # Find critical points by solving the quartic
    from ..core.quartic_solver import solve_quartic, evaluate_polynomial, companion_matrix_roots
    
    # Handle degenerate case: if p4 is (near) zero, polynomial is of lower degree
    if abs(p4) < 1e-15:
        # Check if it's a cubic, quadratic, or lower
        if abs(p3) > 1e-15:
            # Cubic: solve using companion matrix
            cubic_coeffs = np.array([p3, p2, p1, p0])
            roots_complex = companion_matrix_roots(cubic_coeffs)
            roots_s = np.real(roots_complex[np.abs(roots_complex.imag) < 1e-10])
        elif abs(p2) > 1e-15:
            # Quadratic: use quadratic formula
            discriminant = p1 * p1 - 4 * p2 * p0
            if discriminant >= 0:
                roots_s = np.array([
                    (-p1 + np.sqrt(discriminant)) / (2 * p2),
                    (-p1 - np.sqrt(discriminant)) / (2 * p2)
                ])
            else:
                roots_s = np.array([])
        elif abs(p1) > 1e-15:
            # Linear: single root
            roots_s = np.array([-p0 / p1])
        else:
            # Constant: no roots
            roots_s = np.array([])
    else:
        # Full quartic
        roots_s = solve_quartic(p4, p3, p2, p1, p0, real_only=True)
    
    # Verify residuals (only for non-empty roots)
    if len(roots_s) > 0:
        coeffs = np.array([p4, p3, p2, p1, p0])
        residuals = np.abs(evaluate_polynomial(coeffs, roots_s))
        valid_roots = roots_s[residuals < 1e-6]  # Relaxed tolerance for numerical stability
    else:
        valid_roots = np.array([])
    
    # Convert s = tan(φ/2) back to φ: φ = 2 * arctan(s)
    # Also need to check the singularity at φ = π (s → ∞)
    if len(valid_roots) > 0:
        candidate_angles = 2 * np.arctan(valid_roots)
    else:
        candidate_angles = np.array([])
    
    # Add the singularity point φ = π (which corresponds to s → ∞)
    # This is a potential extremum that the Weierstrass substitution misses
    candidate_angles = np.append(candidate_angles, np.pi)
    
    # Evaluate cos(angle) at all candidate points
    min_cos_angle = float('inf')
    
    for phi in candidate_angles:
        # Point on circle
        P = C + R * (u * np.cos(phi) + v * np.sin(phi))
        
        # Compute cos(angle) = (P · a) / ||P||
        norm_P = np.linalg.norm(P)
        if norm_P < 1e-10:
            # Point is at origin (apex), angle is 0
            cos_angle = 1.0
        else:
            cos_angle = np.dot(P, a) / norm_P
        
        if cos_angle < min_cos_angle:
            min_cos_angle = cos_angle
    
    # Check if circle is inside cone
    is_inside = bool(min_cos_angle >= cone_cos_half_angle - 1e-10)
    
    return is_inside, float(min_cos_angle)


def is_cylinder_occluded(
    observer: Union[np.ndarray, 'Point'],
    sphere: Union['Sphere', Tuple[np.ndarray, float]],
    cylinder: Union['Cylinder', dict],
    return_details: bool = False
) -> Union[bool, Tuple[bool, dict]]:
    """
    Check if a cylinder is fully occluded by a sphere from an observer's viewpoint.
    
    This is the main entry point for cylinder occlusion checking, implementing
    the exact analytical criterion from the paper.
    
    The algorithm:
    1. Transform to aligned frame where observer is at origin and sphere is on -z axis
    2. Compute shadow cone parameters
    3. Check both circular edges (top and bottom) using the quartic method
    4. Cylinder is occluded iff both edges are inside the cone
    
    Args:
        observer: 3D coordinates of observer or Point object
        sphere: Sphere object or (center, radius) tuple
        cylinder: Cylinder object or dict with keys (center, axis, radius, height)
        return_details: If True, return additional information
        
    Returns:
        If return_details=False: Boolean indicating if cylinder is fully occluded
        If return_details=True: Tuple of (is_occluded, details_dict)
    """
    from ..primitives.point import Point
    from ..primitives.sphere import Sphere
    from ..primitives.cylinder import Cylinder
    from ..transforms.frame import create_aligned_frame
    from ..core.shadow_cone import compute_shadow_cone
    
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
    
    if isinstance(cylinder, Cylinder):
        cyl_center = cylinder.center
        cyl_axis = cylinder.axis
        cyl_radius = cylinder.radius
        cyl_height = cylinder.height
    else:
        cyl_center = np.asarray(cylinder['center'], dtype=float).flatten()
        cyl_axis = np.asarray(cylinder['axis'], dtype=float).flatten()
        cyl_axis = cyl_axis / np.linalg.norm(cyl_axis)
        cyl_radius = float(cylinder['radius'])
        cyl_height = float(cylinder['height'])
    
    # Create frame transformer
    transformer = create_aligned_frame(observer_pos, sphere_center)
    
    # Compute shadow cone in aligned frame
    cone_apex_aligned = np.array([0.0, 0.0, 0.0])  # Observer at origin
    sphere_center_aligned = transformer.world_to_aligned(sphere_center)
    
    # Distance from observer to sphere center in aligned frame
    dist_to_sphere = np.linalg.norm(sphere_center_aligned)
    
    # Check if observer is inside sphere
    if dist_to_sphere <= sphere_radius:
        # Observer is inside sphere - everything is occluded
        if return_details:
            return True, {'reason': 'observer_inside_sphere'}
        return True
    
    # Compute cone half-angle
    sin_half_angle = sphere_radius / dist_to_sphere
    sin_half_angle = min(sin_half_angle, 1.0)  # Numerical safety
    half_angle = np.arcsin(sin_half_angle)
    cos_half_angle = np.cos(half_angle)
    
    # Transform cylinder to aligned frame
    cyl_center_aligned = transformer.world_to_aligned(cyl_center)
    cyl_axis_aligned = transformer.transform_direction(cyl_axis)
    
    # Compute top and bottom circle centers
    half_height = cyl_height / 2
    bottom_center = cyl_center_aligned - cyl_axis_aligned * half_height
    top_center = cyl_center_aligned + cyl_axis_aligned * half_height
    
    # Get orthonormal basis for circular cross-sections
    # These are perpendicular to cylinder axis
    if abs(abs(cyl_axis_aligned[2]) - 1.0) < 1e-10:
        # Axis is close to z-axis, use x-axis as temp
        temp = np.array([1.0, 0.0, 0.0])
    else:
        temp = np.array([0.0, 0.0, 1.0])
    
    u = np.cross(temp, cyl_axis_aligned)
    u = u / np.linalg.norm(u)
    v = np.cross(cyl_axis_aligned, u)
    v = v / np.linalg.norm(v)
    
    # Check both circular edges
    bottom_inside, bottom_min_cos = check_circle_in_cone(
        bottom_center, cyl_radius, u, v, cos_half_angle
    )
    
    top_inside, top_min_cos = check_circle_in_cone(
        top_center, cyl_radius, u, v, cos_half_angle
    )
    
    is_occluded = bool(bottom_inside and top_inside)
    
    if return_details:
        details = {
            'bottom_inside': bottom_inside,
            'top_inside': top_inside,
            'bottom_min_cos': bottom_min_cos,
            'top_min_cos': top_min_cos,
            'cone_cos_half_angle': cos_half_angle,
            'cone_half_angle': half_angle,
            'sphere_center_aligned': sphere_center_aligned,
            'bottom_center_aligned': bottom_center,
            'top_center_aligned': top_center,
        }
        return is_occluded, details
    
    return is_occluded
