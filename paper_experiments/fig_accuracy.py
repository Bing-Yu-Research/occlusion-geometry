#!/usr/bin/env python
"""
Generate accuracy comparison figure for the paper.
"""
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from occlusion_geometry import Point, Sphere, Cylinder, is_fully_occluded


def generate_accuracy_data(n_tests: int = 1000):
    """Generate accuracy comparison data."""
    rng = np.random.default_rng(42)
    
    results = {
        'analytical': [],
        'sampling_100': [],
        'sampling_1000': [],
        'sampling_5000': [],
    }
    
    for i in range(n_tests):
        try:
            # Random configuration
            observer_pos = rng.normal(0, 20, 3)
            sphere_center = observer_pos + rng.normal(0, 15, 3)
            sphere_radius = rng.uniform(2.0, 8.0)
            
            cylinder_center = observer_pos + rng.normal(0, 20, 3)
            cylinder_axis = rng.normal(0, 1, 3)
            cylinder_axis = cylinder_axis / np.linalg.norm(cylinder_axis)
            cylinder_radius = rng.uniform(0.5, 4.0)
            cylinder_height = rng.uniform(1.0, 8.0)
            
            cylinder = Cylinder(cylinder_center, cylinder_axis, cylinder_radius, cylinder_height)
            
            # Analytical判定
            analytical = is_fully_occluded(Point(observer_pos), Sphere(sphere_center, sphere_radius), cylinder)
            results['analytical'].append(analytical)
            
            # Sampling with different sample counts
            for n_samples in [100, 1000, 5000]:
                sampling_result = sampling_ground_truth(
                    observer_pos, sphere_center, sphere_radius, cylinder, n_samples
                )
                results[f'sampling_{n_samples}'].append(sampling_result)
                
        except Exception as e:
            continue
    
    return results


def sampling_ground_truth(observer, sphere_center, sphere_radius, cylinder, n_samples):
    """Compute ground truth using ray sampling."""
    u, v = cylinder.get_circle_basis()
    angles = np.linspace(0, 2 * np.pi, n_samples // 2, endpoint=False)
    
    bottom_center = cylinder.get_bottom_center()
    top_center = cylinder.get_top_center()
    
    bottom_points = bottom_center[:, np.newaxis] + cylinder.radius * (
        u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
    )
    
    top_points = top_center[:, np.newaxis] + cylinder.radius * (
        u[:, np.newaxis] * np.cos(angles) + v[:, np.newaxis] * np.sin(angles)
    )
    
    all_points = np.hstack([bottom_points, top_points]).T
    
    for point in all_points:
        ray_dir = point - observer
        oc = observer - sphere_center
        
        a = np.dot(ray_dir, ray_dir)
        b = 2 * np.dot(oc, ray_dir)
        c = np.dot(oc, oc) - sphere_radius ** 2
        
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0:
            return False
        
        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)
        
        if not ((0 <= t1 <= 1) or (0 <= t2 <= 1)):
            return False
    
    return True


def main():
    """Generate accuracy figure."""
    print("Generating accuracy comparison data...")
    
    results = generate_accuracy_data(n_tests=500)
    
    # Compute mismatch rates
    n_total = len(results['analytical'])
    
    mismatches = {}
    for key in ['sampling_100', 'sampling_1000', 'sampling_5000']:
        mismatches[key] = sum(
            a != b for a, b in zip(results['analytical'], results[key])
        )
    
    print("\nAccuracy Results:")
    print(f"Total tests: {n_total}")
    print(f"Mismatches (100 samples): {mismatches['sampling_100']} ({mismatches['sampling_100']/n_total*100:.2f}%)")
    print(f"Mismatches (1000 samples): {mismatches['sampling_1000']} ({mismatches['sampling_1000']/n_total*100:.2f}%)")
    print(f"Mismatches (5000 samples): {mismatches['sampling_5000']} ({mismatches['sampling_5000']/n_total*100:.2f}%)")
    
    # Save data for plotting
    os.makedirs('figures', exist_ok=True)
    np.savez('figures/accuracy_data.npz', **results)
    
    print("\nData saved to figures/accuracy_data.npz")


if __name__ == "__main__":
    main()
