"""
Coordinate frame transformations for occlusion problems.

Transforms arbitrary observer-sphere-body configurations to a standard
"cone-aligned" coordinate system where:
- The observer (apex) is at the origin
- The sphere center is on the negative z-axis
- The shadow cone axis aligns with the negative z-axis
"""
import numpy as np
from typing import Tuple, Union
from scipy.spatial.transform import Rotation


class FrameTransformer:
    """
    Handles coordinate transformations between world and aligned frames.
    
    The aligned frame has:
    - Origin at the observer position
    - Negative z-axis pointing toward the sphere center
    """
    
    def __init__(self, observer: np.ndarray, sphere_center: np.ndarray):
        """
        Initialize frame transformer.
        
        Args:
            observer: 3D coordinates of the observer (will become origin)
            sphere_center: 3D coordinates of the sphere center (will be on -z axis)
        """
        self.observer = np.asarray(observer, dtype=float).flatten()
        self.sphere_center = np.asarray(sphere_center, dtype=float).flatten()
        
        if self.observer.shape != (3,) or self.sphere_center.shape != (3,):
            raise ValueError("Observer and sphere center must be 3D")
        
        # Compute transformation
        self._compute_transform()
    
    def _compute_transform(self) -> None:
        """Compute the rotation and translation for the transformation."""
        # Translation: observer goes to origin
        self.translation = -self.observer
        
        # Rotation: sphere center goes to negative z-axis
        vec_to_sphere = self.sphere_center - self.observer
        dist_to_sphere = np.linalg.norm(vec_to_sphere)
        
        if dist_to_sphere < 1e-10:
            raise ValueError("Observer and sphere center cannot coincide")
        
        # Target direction: negative z-axis
        target = np.array([0.0, 0.0, -1.0])
        
        # Current direction: normalized vector to sphere
        source = vec_to_sphere / dist_to_sphere
        
        # Find rotation that aligns source to target
        # Use scipy's align_vectors for robustness
        self.rotation, _ = Rotation.align_vectors(
            target[np.newaxis, :],
            source[np.newaxis, :]
        )
        
        # Store inverse rotation
        self.rotation_inv = self.rotation.inv()
    
    def world_to_aligned(self, points: np.ndarray) -> np.ndarray:
        """
        Transform points from world frame to aligned frame.
        
        Args:
            points: Array of shape (N, 3) or (3,) with world coordinates
            
        Returns:
            Points in aligned frame
        """
        points = np.asarray(points, dtype=float)
        single_point = (points.ndim == 1)
        
        if single_point:
            points = points.reshape(1, 3)
        
        if points.shape[1] != 3:
            raise ValueError(f"Points must be (N, 3), got shape {points.shape}")
        
        # Translate then rotate
        translated = points + self.translation
        aligned = self.rotation.apply(translated)
        
        if single_point:
            return aligned[0]
        return aligned
    
    def aligned_to_world(self, points: np.ndarray) -> np.ndarray:
        """
        Transform points from aligned frame to world frame.
        
        Args:
            points: Array of shape (N, 3) or (3,) with aligned coordinates
            
        Returns:
            Points in world frame
        """
        points = np.asarray(points, dtype=float)
        single_point = (points.ndim == 1)
        
        if single_point:
            points = points.reshape(1, 3)
        
        if points.shape[1] != 3:
            raise ValueError(f"Points must be (N, 3), got shape {points.shape}")
        
        # Rotate then translate (inverse operations)
        rotated = self.rotation_inv.apply(points)
        world = rotated - self.translation
        
        if single_point:
            return world[0]
        return world
    
    def transform_direction(self, direction: np.ndarray) -> np.ndarray:
        """
        Transform a direction vector (no translation).
        
        Args:
            direction: Direction vector in world frame
            
        Returns:
            Direction vector in aligned frame
        """
        direction = np.asarray(direction, dtype=float).flatten()
        return self.rotation.apply(direction)
    
    def inverse_transform_direction(self, direction: np.ndarray) -> np.ndarray:
        """
        Transform a direction vector from aligned to world frame.
        
        Args:
            direction: Direction vector in aligned frame
            
        Returns:
            Direction vector in world frame
        """
        direction = np.asarray(direction, dtype=float).flatten()
        return self.rotation_inv.apply(direction)


def create_aligned_frame(
    observer: Union[np.ndarray, Tuple[float, float, float]],
    sphere_center: Union[np.ndarray, Tuple[float, float, float]]
) -> FrameTransformer:
    """
    Create a frame transformer for the standard aligned frame.
    
    Args:
        observer: 3D coordinates of the observer
        sphere_center: 3D coordinates of the sphere center
        
    Returns:
        FrameTransformer instance
    """
    return FrameTransformer(np.asarray(observer), np.asarray(sphere_center))


def transform_to_aligned_frame(
    points: np.ndarray,
    observer: np.ndarray,
    sphere_center: np.ndarray
) -> np.ndarray:
    """
    Convenience function: transform points to aligned frame.
    
    Args:
        points: Points in world frame
        observer: Observer position in world frame
        sphere_center: Sphere center in world frame
        
    Returns:
        Points in aligned frame
    """
    transformer = create_aligned_frame(observer, sphere_center)
    return transformer.world_to_aligned(points)


def transform_from_aligned_frame(
    points: np.ndarray,
    observer: np.ndarray,
    sphere_center: np.ndarray
) -> np.ndarray:
    """
    Convenience function: transform points from aligned frame.
    
    Args:
        points: Points in aligned frame
        observer: Observer position in world frame
        sphere_center: Sphere center in world frame
        
    Returns:
        Points in world frame
    """
    transformer = create_aligned_frame(observer, sphere_center)
    return transformer.aligned_to_world(points)


def verify_transformation(
    transformer: FrameTransformer,
    tolerance: float = 1e-10
) -> dict:
    """
    Verify that the transformation preserves distances and angles.
    
    Args:
        transformer: FrameTransformer to verify
        tolerance: Numerical tolerance
        
    Returns:
        Dictionary with verification results
    """
    results = {}
    
    # Test 1: Observer goes to origin
    observer_aligned = transformer.world_to_aligned(transformer.observer)
    results['observer_at_origin'] = np.allclose(observer_aligned, 0, atol=tolerance)
    
    # Test 2: Sphere center is on negative z-axis
    sphere_aligned = transformer.world_to_aligned(transformer.sphere_center)
    results['sphere_on_z_axis'] = (
        abs(sphere_aligned[0]) < tolerance and
        abs(sphere_aligned[1]) < tolerance and
        sphere_aligned[2] < 0
    )
    
    # Test 3: Distance preservation
    test_points = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ]) + transformer.observer  # Offset by observer
    
    test_aligned = transformer.world_to_aligned(test_points)
    
    # Compute pairwise distances
    def pairwise_distances(pts):
        n = len(pts)
        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(np.linalg.norm(pts[i] - pts[j]))
        return np.array(dists)
    
    dists_world = pairwise_distances(test_points)
    dists_aligned = pairwise_distances(test_aligned)
    results['distance_preservation'] = np.allclose(dists_world, dists_aligned, atol=tolerance)
    
    # Test 4: Angle preservation
    # Check angles between vectors from observer
    vec1_world = test_points[0] - transformer.observer
    vec2_world = test_points[1] - transformer.observer
    angle_world = np.arccos(np.clip(
        np.dot(vec1_world, vec2_world) / (np.linalg.norm(vec1_world) * np.linalg.norm(vec2_world)),
        -1.0, 1.0
    ))
    
    vec1_aligned = test_aligned[0]  # observer is at origin in aligned frame
    vec2_aligned = test_aligned[1]
    angle_aligned = np.arccos(np.clip(
        np.dot(vec1_aligned, vec2_aligned) / (np.linalg.norm(vec1_aligned) * np.linalg.norm(vec2_aligned)),
        -1.0, 1.0
    ))
    results['angle_preservation'] = abs(angle_world - angle_aligned) < tolerance
    
    # Test 5: Round-trip
    test_point = transformer.observer + np.array([1.0, 2.0, 3.0])
    aligned = transformer.world_to_aligned(test_point)
    round_trip = transformer.aligned_to_world(aligned)
    results['round_trip'] = np.allclose(test_point, round_trip, atol=tolerance)
    
    return results
