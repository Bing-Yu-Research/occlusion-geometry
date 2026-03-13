#!/usr/bin/env python
"""
Generate scenario illustration for the paper.

This script creates a 2D illustration of the occlusion scenario showing:
- Observer point
- Spherical occluder
- Shadow cone (umbra)
- Occluded cylinder
"""
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from occlusion_geometry import Point, Sphere, Cylinder, compute_shadow_cone


def generate_scenario_data():
    """Generate scenario data for visualization."""
    observer = np.array([0.0, 0.0])
    sphere_center = np.array([0.0, -10.0])
    sphere_radius = 5.0
    
    # Shadow cone parameters
    dist_to_sphere = np.linalg.norm(sphere_center - observer)
    half_angle = np.arcsin(sphere_radius / dist_to_sphere)
    
    # Cylinder
    cylinder_center = np.array([0.0, -15.0])
    cylinder_radius = 2.0
    cylinder_height = 5.0
    
    return {
        'observer': observer,
        'sphere_center': sphere_center,
        'sphere_radius': sphere_radius,
        'half_angle': half_angle,
        'cylinder_center': cylinder_center,
        'cylinder_radius': cylinder_radius,
        'cylinder_height': cylinder_height,
    }


def main():
    """Generate scenario data."""
    print("Generating scenario data...")
    
    data = generate_scenario_data()
    
    # Save data
    os.makedirs('figures', exist_ok=True)
    np.savez('figures/scenario_data.npz', **data)
    
    print("\nScenario parameters:")
    print(f"  Observer: {data['observer']}")
    print(f"  Sphere center: {data['sphere_center']}, radius: {data['sphere_radius']}")
    print(f"  Cone half-angle: {np.degrees(data['half_angle']):.1f}°")
    print(f"  Cylinder center: {data['cylinder_center']}, radius: {data['cylinder_radius']}")
    
    print("\nData saved to figures/scenario_data.npz")
    print("\nNote: Use external plotting tools (e.g., matplotlib, TikZ) to")
    print("      create the actual figure from this data.")


if __name__ == "__main__":
    main()
