"""
Scaling benchmark: test how performance scales with problem size.
"""
import numpy as np
import time
import sys
sys.path.insert(0, '../src')

from occlusion_geometry import Point, Sphere, Cylinder, is_fully_occluded


def benchmark_scaling_vs_vertices():
    """Benchmark how performance scales with vertex count (for polyhedra)."""
    # This is more relevant for prisms with varying n_sides
    from occlusion_geometry import Prism
    
    observer = Point([0, 0, 0])
    sphere = Sphere([0, 0, -10], 5)
    
    n_sides_list = [3, 4, 5, 6, 8, 10, 12, 16, 20, 32]
    times = []
    
    for n_sides in n_sides_list:
        prism = Prism([0, 0, -15], [0, 0, 1], n_sides, 2, 5)
        
        # Warmup
        for _ in range(10):
            is_fully_occluded(observer, sphere, prism)
        
        # Benchmark
        n_iterations = 100
        start = time.perf_counter()
        for _ in range(n_iterations):
            is_fully_occluded(observer, sphere, prism)
        elapsed = time.perf_counter() - start
        
        times.append(elapsed / n_iterations)
    
    return n_sides_list, times


def benchmark_scaling_vs_batch_size():
    """Benchmark how performance scales with batch size."""
    rng = np.random.default_rng(42)
    
    observer = Point([0, 0, 0])
    sphere = Sphere([0, 0, -10], 5)
    
    batch_sizes = [1, 10, 100, 500, 1000, 5000]
    times_per_query = []
    
    for batch_size in batch_sizes:
        # Generate random cylinders
        cylinders = []
        for _ in range(batch_size):
            center = rng.normal(0, 5, 3)
            axis = rng.normal(0, 1, 3)
            axis = axis / np.linalg.norm(axis)
            radius = rng.uniform(0.5, 2.0)
            height = rng.uniform(1.0, 4.0)
            cylinders.append(Cylinder(center, axis, radius, height))
        
        # Warmup
        for cyl in cylinders[:min(10, batch_size)]:
            is_fully_occluded(observer, sphere, cyl)
        
        # Benchmark
        start = time.perf_counter()
        for cyl in cylinders:
            is_fully_occluded(observer, sphere, cyl)
        elapsed = time.perf_counter() - start
        
        times_per_query.append(elapsed / batch_size)
    
    return batch_sizes, times_per_query


def print_scaling_results(n_sides_list, prism_times, batch_sizes, batch_times):
    """Print scaling benchmark results."""
    print("=" * 60)
    print("SCALING BENCHMARK RESULTS")
    print("=" * 60)
    print()
    print("Prism occlusion vs number of sides (vertices):")
    print(f"{'N sides':>10} | {'N vertices':>12} | {'Time (µs)':>12}")
    print("-" * 40)
    for n_sides, t in zip(n_sides_list, prism_times):
        n_vertices = 2 * n_sides
        print(f"{n_sides:>10} | {n_vertices:>12} | {t * 1e6:>12.2f}")
    
    print()
    print("Batch query performance:")
    print(f"{'Batch size':>12} | {'Time/query (µs)':>18}")
    print("-" * 35)
    for batch_size, t in zip(batch_sizes, batch_times):
        print(f"{batch_size:>12} | {t * 1e6:>18.2f}")
    
    print("=" * 60)


if __name__ == "__main__":
    print("Running scaling benchmarks...")
    print()
    
    n_sides_list, prism_times = benchmark_scaling_vs_vertices()
    batch_sizes, batch_times = benchmark_scaling_vs_batch_size()
    
    print_scaling_results(n_sides_list, prism_times, batch_sizes, batch_times)
