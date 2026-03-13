"""
Shadow cone computation for spherical occluders.

The shadow cone (umbra) is the region of space completely hidden from
the observer by the spherical occluder.
"""
import numpy as np
from typing import Tuple, Union


class ShadowCone:
    """
    Represents a shadow cone (umbra) cast by a spherical occluder.
    
    The shadow cone is defined by:
    - apex: The observer position (cone vertex)
    - axis: Unit vector pointing from apex toward sphere center
    - half_angle: Half-angle of the cone (in radians)
    
    Attributes:
        apex: 3D coordinates of the cone apex (observer position)
        axis: Unit vector along the cone axis
        half_angle: Half-angle of the cone in radians
        sin_half_angle: Sine of the half-angle
        cos_half_angle: Cosine of the half-angle
    """
    
    def __init__(self, apex: np.ndarray, axis: np.ndarray, half_angle: float):
        """
        Initialize a shadow cone.
        
        Args:
            apex: 3D coordinates of the cone apex
            axis: Unit vector along the cone axis
            half_angle: Half-angle of the cone in radians (0 to pi/2)
        """
        self.apex = np.asarray(apex, dtype=float).flatten()
        if self.apex.shape != (3,):
            raise ValueError(f"Apex must be 3D, got shape {self.apex.shape}")
        
        self.axis = np.asarray(axis, dtype=float).flatten()
        if self.axis.shape != (3,):
            raise ValueError(f"Axis must be 3D, got shape {self.axis.shape}")
        
        # Ensure axis is unit vector
        axis_norm = np.linalg.norm(self.axis)
        if axis_norm < 1e-10:
            raise ValueError("Axis vector cannot be zero")
        self.axis = self.axis / axis_norm
        
        if half_angle < 0 or half_angle > np.pi / 2:
            raise ValueError(f"Half-angle must be in [0, pi/2], got {half_angle}")
        self.half_angle = float(half_angle)
        self.sin_half_angle = np.sin(half_angle)
        self.cos_half_angle = np.cos(half_angle)
    
    def __repr__(self) -> str:
        return f"ShadowCone(apex={self.apex}, axis={self.axis}, half_angle={self.half_angle:.6f})"
    
    def contains(self, point: np.ndarray, tolerance: float = 1e-10) -> bool:
        """
        Check if a point is inside or on the shadow cone.
        
        A point P is inside the cone if the angle between (P - apex) and axis
        is less than or equal to the half-angle.
        
        Args:
            point: 3D coordinates of the point to check
            tolerance: Numerical tolerance for the check
            
        Returns:
            True if point is inside or on the cone, False otherwise
        """
        point = np.asarray(point, dtype=float).flatten()
        if point.shape != (3,):
            raise ValueError(f"Point must be 3D, got shape {point.shape}")
        
        # Vector from apex to point
        vec = point - self.apex
        vec_norm = np.linalg.norm(vec)
        
        # If point is at apex, it's inside
        if vec_norm < tolerance:
            return True
        
        # Compute cosine of angle between vec and axis
        cos_angle = np.dot(vec, self.axis) / vec_norm
        
        # Point is inside if angle <= half_angle, i.e., cos(angle) >= cos(half_angle)
        return cos_angle >= self.cos_half_angle - tolerance
    
    def angle_to_point(self, point: np.ndarray) -> float:
        """
        Compute the angle between the cone axis and the vector to a point.
        
        Args:
            point: 3D coordinates of the point
            
        Returns:
            Angle in radians between axis and (point - apex)
        """
        point = np.asarray(point, dtype=float).flatten()
        vec = point - self.apex
        vec_norm = np.linalg.norm(vec)
        
        if vec_norm < 1e-10:
            return 0.0
        
        cos_angle = np.dot(vec, self.axis) / vec_norm
        # Clamp to [-1, 1] to avoid numerical errors
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.arccos(cos_angle)
    
    def get_cos_angle_to_point(self, point: np.ndarray) -> float:
        """
        Compute the cosine of the angle between axis and vector to point.
        
        Args:
            point: 3D coordinates of the point
            
        Returns:
            Cosine of the angle (higher means smaller angle)
        """
        point = np.asarray(point, dtype=float).flatten()
        vec = point - self.apex
        vec_norm = np.linalg.norm(vec)
        
        if vec_norm < 1e-10:
            return 1.0  # cos(0) = 1
        
        return np.dot(vec, self.axis) / vec_norm


def compute_shadow_cone(
    observer: Union[np.ndarray, 'Point'],
    sphere_center: Union[np.ndarray, 'Point'],
    sphere_radius: float
) -> ShadowCone:
    """
    Compute the shadow cone (umbra) cast by a spherical occluder.
    
    The shadow cone is the region of space completely hidden from the observer
    by the sphere. It's bounded by the tangent lines from the observer to the sphere.
    
    Args:
        observer: 3D coordinates of the observer (point A)
        sphere_center: 3D coordinates of the sphere center
        sphere_radius: Radius of the sphere (must be positive)
        
    Returns:
        ShadowCone object representing the umbra
        
    Raises:
        ValueError: If sphere_radius <= 0 or observer is inside sphere
    """
    from ..primitives.point import Point
    
    # Convert to arrays if needed
    if isinstance(observer, Point):
        observer = observer.position
    else:
        observer = np.asarray(observer, dtype=float).flatten()
    
    if isinstance(sphere_center, Point):
        sphere_center = sphere_center.position
    else:
        sphere_center = np.asarray(sphere_center, dtype=float).flatten()
    
    if observer.shape != (3,) or sphere_center.shape != (3,):
        raise ValueError("Observer and sphere center must be 3D")
    
    if sphere_radius <= 0:
        raise ValueError(f"Sphere radius must be positive, got {sphere_radius}")
    
    # Vector from observer to sphere center
    vec_to_sphere = sphere_center - observer
    dist_to_sphere = np.linalg.norm(vec_to_sphere)
    
    # Check if observer is inside or on the sphere
    if dist_to_sphere <= sphere_radius:
        raise ValueError("Observer is inside or on the sphere - no shadow cone exists")
    
    # Compute half-angle using geometry
    # sin(half_angle) = sphere_radius / dist_to_sphere
    sin_half_angle = sphere_radius / dist_to_sphere
    half_angle = np.arcsin(sin_half_angle)
    
    # Axis points from observer toward sphere center
    axis = vec_to_sphere / dist_to_sphere
    
    return ShadowCone(observer, axis, half_angle)


def compute_shadow_cone_safe(
    observer: Union[np.ndarray, 'Point'],
    sphere_center: Union[np.ndarray, 'Point'],
    sphere_radius: float
) -> Tuple[ShadowCone, bool]:
    """
    Safely compute the shadow cone, returning a flag if observer is inside sphere.
    
    Args:
        observer: 3D coordinates of the observer
        sphere_center: 3D coordinates of the sphere center
        sphere_radius: Radius of the sphere
        
    Returns:
        Tuple of (ShadowCone or None, success_flag)
        If observer is inside sphere, returns (None, False)
    """
    try:
        cone = compute_shadow_cone(observer, sphere_center, sphere_radius)
        return cone, True
    except ValueError:
        return None, False
