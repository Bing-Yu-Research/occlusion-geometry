"""
Pytest fixtures for occlusion-geometry tests.
"""
import numpy as np
import pytest


@pytest.fixture
def rng():
    """Random number generator with fixed seed for reproducibility."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_observer():
    """Sample observer position."""
    return np.array([0.0, 0.0, 0.0])


@pytest.fixture
def sample_sphere():
    """Sample sphere (center, radius)."""
    return (np.array([0.0, 0.0, -10.0]), 5.0)


@pytest.fixture
def sample_cylinder():
    """Sample cylinder."""
    from occlusion_geometry import Cylinder
    return Cylinder(
        center=[0.0, 0.0, -15.0],
        axis=[0.0, 0.0, 1.0],
        radius=2.0,
        height=5.0
    )


@pytest.fixture
def random_point_on_sphere(rng):
    """Generate a random point on a sphere surface."""
    def _generate(center, radius):
        # Random direction
        theta = rng.uniform(0, 2 * np.pi)
        phi = np.arccos(rng.uniform(-1, 1))
        
        direction = np.array([
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi)
        ])
        
        return center + radius * direction
    
    return _generate


@pytest.fixture
def random_cylinder(rng):
    """Generate a random cylinder."""
    from occlusion_geometry import Cylinder
    
    def _generate():
        center = rng.normal(0, 10, 3)
        axis = rng.normal(0, 1, 3)
        axis = axis / np.linalg.norm(axis)
        radius = rng.uniform(0.5, 5.0)
        height = rng.uniform(1.0, 10.0)
        
        return Cylinder(center, axis, radius, height)
    
    return _generate


@pytest.fixture
def random_sphere(rng):
    """Generate a random sphere."""
    from occlusion_geometry import Sphere
    
    def _generate():
        center = rng.normal(0, 10, 3)
        radius = rng.uniform(1.0, 5.0)
        return Sphere(center, radius)
    
    return _generate


@pytest.fixture
def random_observer(rng):
    """Generate a random observer position."""
    def _generate():
        return rng.normal(0, 20, 3)
    
    return _generate
