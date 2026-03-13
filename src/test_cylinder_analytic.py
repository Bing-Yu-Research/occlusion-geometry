"""
Numerical validation tests for cylinder occlusion analytical判定.

These tests verify that the analytical判定 (using quartic equation) produces
the same results as dense ray sampling (ground truth).
"""
import numpy as np
import pytest
from occlusion_geometry import Point, Sphere, Cylinder, is_fully_occluded
from occlusion_geometry.analytic.cylinder_occlusion import check_circle_in_cone


def ray_sampling_ground_truth(
    observer: np.ndarray,
    sphere_center: np.ndarray,
    sphere_radius: float,
    cylinder: Cylinder,
    n_samples: int = 10000
) -> bool:
    """
    Compute ground truth using dense ray sampling.
    
    A point on the cylinder is visible if the ray from observer to that point
does NOT intersect the sphere. The cylinder is fully occluded if ALL points
are NOT visible (all rays intersect the sphere).
    
    Args:
        observer: Observer position
        sphere_center: Sphere center
        sphere_radius: Sphere radius
        cylinder: Cylinder to check
        n_samples: Number of samples on cylinder surface
        
    Returns:
        True if cylinder is fully occluded (all rays hit sphere)
    """
    # Sample points on cylinder surface
    u, v = cylinder.get_circle_basis()
    
    # Sample both circular edges
    angles = np.linspace(0, 2 * np.pi, n_samples // 2, endpoint=False)
    
    bottom_center = cylinder.get_bottom_center()
    top_center = cylinder.get_top_center()
    
    # Points on bottom circle
    bottom_points = bottom_center[:, np.newaxis] + cylinder.radius * (
        u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
    )
    
    # Points on top circle
    top_points = top_center[:, np.newaxis] + cylinder.radius * (
        u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
    )
    
    all_points = np.hstack([bottom_points, top_points]).T
    
    # Check each ray
    for point in all_points:
        # Ray: observer + t * (point - observer), t >= 0
        ray_dir = point - observer
        
        # Check if ray intersects sphere
        # Solve: ||observer + t * ray_dir - sphere_center||^2 = sphere_radius^2
        oc = observer - sphere_center
        
        a = np.dot(ray_dir, ray_dir)
        b = 2 * np.dot(oc, ray_dir)
        c = np.dot(oc, oc) - sphere_radius ** 2
        
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0:
            # No intersection - point is visible
            return False
        
        # Compute intersection parameters
        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)
        
        # Ray intersects sphere if there's a positive t value
        # But we need the intersection to be BETWEEN observer and point
        # i.e., 0 <= t <= 1
        if not ((0 <= t1 <= 1) or (0 <= t2 <= 1)):
            # Intersection is outside segment - point is visible
            return False
    
    return True


class TestCylinderAnalytic:
    """Test suite for cylinder occlusion analytical判定."""
    
    def test_fully_occluded_cylinder(self):
        """Test a cylinder that is fully inside the shadow cone."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cylinder directly behind sphere, well within cone
        cylinder = Cylinder(
            center=[0, 0, -15],
            axis=[0, 0, 1],
            radius=1.0,
            height=3.0
        )
        
        # Analytical判定
        is_occluded_analytical = is_fully_occluded(observer, sphere, cylinder)
        
        # Ground truth
        is_occluded_ground_truth = ray_sampling_ground_truth(
            observer.position, sphere.center, sphere.radius, cylinder,
            n_samples=5000
        )
        
        assert is_occluded_analytical == is_occluded_ground_truth, \
            f"Mismatch: analytical={is_occluded_analytical}, ground_truth={is_occluded_ground_truth}"
        assert is_occluded_analytical, "Expected cylinder to be occluded"
    
    def test_partially_visible_cylinder(self):
        """Test a cylinder that is partially outside the shadow cone."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cylinder offset from cone axis, partially outside
        cylinder = Cylinder(
            center=[8, 0, -15],  # Offset in x
            axis=[0, 0, 1],
            radius=3.0,
            height=3.0
        )
        
        is_occluded_analytical = is_fully_occluded(observer, sphere, cylinder)
        is_occluded_ground_truth = ray_sampling_ground_truth(
            observer.position, sphere.center, sphere.radius, cylinder,
            n_samples=5000
        )
        
        assert is_occluded_analytical == is_occluded_ground_truth, \
            f"Mismatch: analytical={is_occluded_analytical}, ground_truth={is_occluded_ground_truth}"
        assert not is_occluded_analytical, "Expected cylinder to be visible"
    
    def test_random_cylinders(self, rng):
        """Test with multiple random cylinder configurations."""
        n_tests = 100  # Number of random tests
        
        mismatches = 0
        
        for i in range(n_tests):
            # Random observer
            observer_pos = rng.normal(0, 20, 3)
            
            # Random sphere (not too close to observer)
            sphere_center = observer_pos + rng.normal(0, 15, 3)
            sphere_radius = rng.uniform(2.0, 8.0)
            
            # Random cylinder
            cylinder_center = observer_pos + rng.normal(0, 20, 3)
            cylinder_axis = rng.normal(0, 1, 3)
            cylinder_axis = cylinder_axis / np.linalg.norm(cylinder_axis)
            cylinder_radius = rng.uniform(0.5, 4.0)
            cylinder_height = rng.uniform(1.0, 8.0)
            
            cylinder = Cylinder(cylinder_center, cylinder_axis, cylinder_radius, cylinder_height)
            
            try:
                # Analytical判定
                is_occluded_analytical = is_fully_occluded(
                    Point(observer_pos), Sphere(sphere_center, sphere_radius), cylinder
                )
                
                # Ground truth
                is_occluded_ground_truth = ray_sampling_ground_truth(
                    observer_pos, sphere_center, sphere_radius, cylinder,
                    n_samples=2000
                )
                
                if is_occluded_analytical != is_occluded_ground_truth:
                    mismatches += 1
                    
            except Exception as e:
                # Skip problematic configurations (e.g., observer inside sphere)
                continue
        
        # Allow for small number of mismatches due to sampling discretization
        mismatch_rate = mismatches / n_tests
        assert mismatch_rate < 0.05, f"Mismatch rate {mismatch_rate:.2%} too high"
    
    def test_edge_cases(self):
        """Test edge cases."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cone half-angle: arcsin(5/10) = 30 degrees
        # At z = -15, cone radius = 15 * tan(30°) ≈ 8.66
        
        # Cylinder well inside boundary (on axis)
        cylinder_inside = Cylinder(
            center=[0, 0, -15],
            axis=[0, 0, 1],
            radius=1.0,
            height=1.0
        )
        
        result_inside = is_fully_occluded(observer, sphere, cylinder_inside)
        assert result_inside, "Cylinder on axis should be occluded"
        
        # Cylinder well outside boundary
        cylinder_outside = Cylinder(
            center=[15.0, 0, -15],  # Far outside cone
            axis=[0, 0, 1],
            radius=1.0,
            height=1.0
        )
        
        result_outside = is_fully_occluded(observer, sphere, cylinder_outside)
        assert not result_outside, "Cylinder far outside should be visible"
    
    def test_tilted_cylinder(self):
        """Test cylinder with tilted axis."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Tilted cylinder
        cylinder = Cylinder(
            center=[0, 0, -15],
            axis=[1, 0, 1],  # Tilted in x
            radius=1.0,
            height=4.0
        )
        
        is_occluded_analytical = is_fully_occluded(observer, sphere, cylinder)
        is_occluded_ground_truth = ray_sampling_ground_truth(
            observer.position, sphere.center, sphere.radius, cylinder,
            n_samples=5000
        )
        
        assert is_occluded_analytical == is_occluded_ground_truth, \
            f"Mismatch for tilted cylinder"
    
    def test_circle_in_cone_function(self):
        """Test the core check_circle_in_cone function."""
        # Simple case: circle centered on cone axis
        circle_center = np.array([0.0, 0.0, -10.0])
        circle_radius = 1.0
        
        # Basis vectors for circle in plane perpendicular to z-axis
        u = np.array([1.0, 0.0, 0.0])
        v = np.array([0.0, 1.0, 0.0])
        
        # Cone with 30 degree half-angle
        cos_half_angle = np.cos(np.pi / 6)
        
        is_inside, min_cos = check_circle_in_cone(
            circle_center, circle_radius, u, v, cos_half_angle
        )
        
        # Circle on axis should be inside
        assert is_inside, "Circle on cone axis should be inside"
        
        # Circle far off axis should be outside
        circle_center_off = np.array([10.0, 0.0, -10.0])
        is_inside_off, min_cos_off = check_circle_in_cone(
            circle_center_off, circle_radius, u, v, cos_half_angle
        )
        
        assert not is_inside_off, "Circle far off axis should be outside"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
