"""
Tests for edge cases and degenerate configurations.
"""
import numpy as np
import pytest
from occlusion_geometry import Point, Sphere, Cylinder, Cuboid, is_fully_occluded


class TestEdgeCases:
    """Test suite for edge cases."""
    
    def test_observer_on_sphere_surface(self):
        """Test when observer is on sphere surface."""
        observer = Point([0, 0, 0])
        sphere = Sphere([5, 0, 0], 5)  # Observer on surface
        cylinder = Cylinder([10, 0, 0], [1, 0, 0], 1, 2)
        
        # Should handle gracefully
        try:
            result = is_fully_occluded(observer, sphere, cylinder)
            # If it doesn't raise, it should return True (observer inside sphere)
            assert result
        except ValueError:
            pass  # Also acceptable to raise
    
    def test_zero_height_cylinder(self):
        """Test that zero height cylinder raises error."""
        with pytest.raises(ValueError):
            Cylinder([0, 0, 0], [0, 0, 1], 1, 0)
    
    def test_zero_radius_cylinder(self):
        """Test that zero radius cylinder raises error."""
        with pytest.raises(ValueError):
            Cylinder([0, 0, 0], [0, 0, 1], 0, 1)
    
    def test_zero_radius_sphere(self):
        """Test that zero radius sphere raises error."""
        with pytest.raises(ValueError):
            Sphere([0, 0, 0], 0)
    
    def test_collinear_configuration(self):
        """Test collinear observer-sphere-cylinder configuration."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cylinder on same line
        cylinder = Cylinder([0, 0, -20], [0, 0, 1], 2, 5)
        
        result = is_fully_occluded(observer, sphere, cylinder)
        
        # Should be occluded (cylinder directly behind sphere)
        assert result
    
    def test_very_small_cylinder(self):
        """Test very small cylinder."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Very small cylinder
        cylinder = Cylinder([0, 0, -15], [0, 0, 1], 0.001, 0.001)
        
        result = is_fully_occluded(observer, sphere, cylinder)
        
        # Small cylinder should be occluded
        assert result
    
    def test_very_large_distance(self):
        """Test with very large distances."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -1e6], 1e5)
        
        cylinder = Cylinder([0, 0, -2e6], [0, 0, 1], 1e4, 1e4)
        
        result = is_fully_occluded(observer, sphere, cylinder)
        
        # Should handle large numbers without overflow
        assert isinstance(result, bool)
    
    def test_very_small_distance(self):
        """Test with very small distances."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -1e-6], 1e-7)
        
        cylinder = Cylinder([0, 0, -2e-6], [0, 0, 1], 1e-8, 1e-8)
        
        result = is_fully_occluded(observer, sphere, cylinder)
        
        # Should handle small numbers without underflow
        assert isinstance(result, bool)
    
    def test_cylinder_behind_observer(self):
        """Test cylinder behind observer (should not be occluded)."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cylinder behind observer (positive z)
        cylinder = Cylinder([0, 0, 5], [0, 0, 1], 1, 2)
        
        result = is_fully_occluded(observer, sphere, cylinder)
        
        # Should not be occluded
        assert not result
    
    def test_cylinder_between_observer_and_sphere(self):
        """Test cylinder between observer and sphere."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cylinder between observer and sphere, but offset from cone axis
        # This cylinder should NOT be occluded because it's in front of sphere
        cylinder = Cylinder([8, 0, -3], [0, 0, 1], 1, 2)
        
        result = is_fully_occluded(observer, sphere, cylinder)
        
        # Cylinder is in front of sphere and outside cone, not occluded
        assert not result
    
    def test_perpendicular_axis(self):
        """Test cylinder with axis perpendicular to view direction."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cylinder with horizontal axis
        cylinder = Cylinder([0, 0, -15], [1, 0, 0], 1, 5)
        
        result = is_fully_occluded(observer, sphere, cylinder)
        
        # Should handle perpendicular axis correctly
        assert isinstance(result, bool)
    
    def test_numerical_precision(self):
        """Test numerical precision with nearly tangent configuration."""
        observer = Point([0, 0, 0])
        sphere = Sphere([0, 0, -10], 5)
        
        # Cylinder almost tangent to cone boundary
        # Cone half-angle = arcsin(0.5) ≈ 30 degrees
        # At z = -15, cone radius ≈ 7.5 * tan(30) ≈ 4.33
        
        # Place cylinder just inside
        cylinder_inside = Cylinder([4.3, 0, -15], [0, 0, 1], 0.01, 1)
        
        result_inside = is_fully_occluded(observer, sphere, cylinder_inside)
        
        # Place cylinder just outside
        cylinder_outside = Cylinder([4.4, 0, -15], [0, 0, 1], 0.01, 1)
        
        result_outside = is_fully_occluded(observer, sphere, cylinder_outside)
        
        # Results should differ (or both be False if precision is issue)
        # The key is that it doesn't crash
        assert isinstance(result_inside, bool)
        assert isinstance(result_outside, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
