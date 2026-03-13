#!/usr/bin/env python
"""
Generate speed comparison figure for the paper.
"""
import numpy as np
import time
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from occlusion_geometry import Point, Sphere, Cylinder, Cuboid, Prism, is_fully_occluded


def benchmark_analytical(n_iterations: int = 1000):
    """Benchmark analytical method."""
    observer = Point([0, 0, 0])
    sphere = Sphere([0, 0, -10], 5)
    cylinder = Cylinder([0, 0, -15], [0, 0, 1], 2, 5)
    
    # Warmup
    for _ in range(10):
        is_fully_occluded(observer, sphere, cylinder)
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(n_iterations):
        is_fully_occluded(observer, sphere, cylinder)
    elapsed = time.perf_counter() - start
    
    return elapsed / n_iterations


def benchmark_sampling(n_samples: int, n_iterations: int = 100):
    """Benchmark sampling method."""
    observer = Point([0, 0, 0])
    sphere = Sphere([0, 0, -10], 5)
    cylinder = Cylinder([0, 0, -15], [0, 0, 1], 2, 5)
    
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
    
    # Warmup
    for _ in range(5):
        for point in all_points:
            ray_dir = point - observer.position
            oc = observer.position - sphere.center
            a = np.dot(ray_dir, ray_dir)
            b = 2 * np.dot(oc, ray_dir)
            c = np.dot(oc, oc) - sphere.radius ** 2
            discriminant = b * b - 4 * a * c
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(n_iterations):
        for point in all_points:
            ray_dir = point - observer.position
            oc = observer.position - sphere.center
            a = np.dot(ray_dir, ray_dir)
            b = 2 * np.dot(oc, ray_dir)
            c = np.dot(oc, oc) - sphere.radius ** 2
            discriminant = b * b - 4 * a * c
    elapsed = time.perf_counter() - start
    
    return elapsed / n_iterations


def main():
    """Generate speed comparison data."""
    print("Benchmarking analytical method...")
    analytical_time = benchmark_analytical(n_iterations=10000)
    
    print("Benchmarking sampling methods...")
    sample_counts = [100, 500, 1000, 5000]
    sampling_times = []
    
    for n_samples in sample_counts:
        t = benchmark_sampling(n_samples, n_iterations=100)
        sampling_times.append(t)
        print(f"  {n_samples} samples: {t*1e6:.2f} µs")
    
    print(f"\nAnalytical method: {analytical_time*1e6:.2f} µs")
    
    # Save data
    os.makedirs('figures', exist_ok=True)
    np.savez('figures/speed_data.npz',
             analytical_time=analytical_time,
             sample_counts=sample_counts,
             sampling_times=sampling_times)
    
    print("\nData saved to figures/speed_data.npz")


if __name__ == "__main__":
    main()
