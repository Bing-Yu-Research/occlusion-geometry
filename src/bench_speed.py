"""
Speed benchmark for occlusion-geometry.

Compares:
    1. Analytical method: is_fully_occluded(...)
    2. Surface-sampling baseline: dense whole-surface sampling + segment-sphere intersection

Geometries:
    - Cylinder
    - Cuboid
    - Prism
    - Frustum
    - ConvexBody

Outputs:
    - CSV summary
    - PNG plots

Run:
    python benchmarks/bench_speed_plot.py
"""

import os
import sys
import time
import math
import csv
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Import path
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
OUT_DIR = os.path.join(PROJECT_ROOT, "benchmarks", "results")

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

os.makedirs(OUT_DIR, exist_ok=True)

from occlusion_geometry import (
    Point,
    Sphere,
    Cylinder,
    Cuboid,
    Prism,
    Frustum,
    ConvexBody,
    is_fully_occluded,
)

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def normalize(v: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(-1)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError("Zero-length vector cannot be normalized")
    return v / n


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    return normalize(rng.normal(size=3))


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    M = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(M)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def segment_intersects_sphere(
    p0: np.ndarray,
    p1: np.ndarray,
    center: np.ndarray,
    radius: float,
    eps: float = 1e-12,
) -> bool:
    d = p1 - p0
    oc = p0 - center

    a = np.dot(d, d)
    if a < eps:
        return np.dot(oc, oc) <= radius * radius + eps

    b = 2.0 * np.dot(oc, d)
    c = np.dot(oc, oc) - radius * radius

    disc = b * b - 4.0 * a * c
    if disc < -eps:
        return False

    disc = max(disc, 0.0)
    sqrt_disc = np.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)

    return ((-eps <= t1 <= 1.0 + eps) or (-eps <= t2 <= 1.0 + eps))


def all_sampled_points_occluded(
    observer: np.ndarray,
    sphere_center: np.ndarray,
    sphere_radius: float,
    sampled_points: np.ndarray,
) -> bool:
    for p in sampled_points:
        if not segment_intersects_sphere(observer, p, sphere_center, sphere_radius):
            return False
    return True


# ---------------------------------------------------------------------
# Random scene generation
# ---------------------------------------------------------------------
def generate_random_observer_sphere(rng: np.random.Generator):
    observer = rng.normal(0.0, 20.0, size=3)

    while True:
        sphere_center = observer + rng.normal(0.0, 15.0, size=3)
        sphere_radius = rng.uniform(1.0, 6.0)
        if np.linalg.norm(sphere_center - observer) > 1.5 * sphere_radius:
            break

    return Point(observer), Sphere(sphere_center, sphere_radius)


def generate_random_cylinder(rng: np.random.Generator) -> Cylinder:
    center = rng.normal(0.0, 20.0, size=3)
    axis = random_unit_vector(rng)
    radius = rng.uniform(0.5, 4.0)
    height = rng.uniform(0.5, 8.0)
    return Cylinder(center=center, axis=axis, radius=radius, height=height)


def generate_random_cuboid(rng: np.random.Generator) -> Cuboid:
    center = rng.normal(0.0, 20.0, size=3)
    axes = random_rotation_matrix(rng)
    dims = rng.uniform(0.5, 8.0, size=3)
    return Cuboid(center=center, axes=axes, dimensions=dims)


def generate_random_prism(rng: np.random.Generator) -> Prism:
    center = rng.normal(0.0, 20.0, size=3)
    axis = random_unit_vector(rng)
    n_sides = int(rng.integers(3, 9))
    circumradius = rng.uniform(0.5, 5.0)
    height = rng.uniform(0.5, 8.0)
    return Prism(center=center, axis=axis, n_sides=n_sides, circumradius=circumradius, height=height)


def generate_random_frustum(rng: np.random.Generator) -> Frustum:
    bottom_center = rng.normal(0.0, 20.0, size=3)
    axis = random_unit_vector(rng)
    height = rng.uniform(0.5, 8.0)
    top_center = bottom_center + axis * height
    bottom_radius = rng.uniform(0.5, 5.0)
    top_radius = rng.uniform(0.5, 5.0)
    n_sides = int(rng.integers(3, 9))
    return Frustum(
        bottom_center=bottom_center,
        top_center=top_center,
        bottom_radius=bottom_radius,
        top_radius=top_radius,
        n_sides=n_sides,
    )


def generate_random_convex_body(rng: np.random.Generator) -> ConvexBody:
    choice = int(rng.integers(0, 3))
    if choice == 0:
        body = generate_random_cuboid(rng)
        vertices = body.get_vertices()
    elif choice == 1:
        body = generate_random_prism(rng)
        vertices = body.get_vertices()
    else:
        body = generate_random_frustum(rng)
        vertices = body.get_vertices()
    return ConvexBody.from_vertices(vertices)


# ---------------------------------------------------------------------
# Surface sampling helpers
# ---------------------------------------------------------------------
def triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a))


def sample_triangle_uniform(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n <= 0:
        return np.empty((0, 3), dtype=float)

    r1 = rng.random(n)
    r2 = rng.random(n)

    mask = (r1 + r2) > 1.0
    r1[mask] = 1.0 - r1[mask]
    r2[mask] = 1.0 - r2[mask]

    return a + np.outer(r1, b - a) + np.outer(r2, c - a)


def sample_triangulated_surface(
    vertices: np.ndarray,
    tri_faces: list,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_samples <= 0:
        return np.empty((0, 3), dtype=float)

    areas = []
    valid_faces = []
    for f in tri_faces:
        i, j, k = f
        a, b, c = vertices[i], vertices[j], vertices[k]
        area = triangle_area(a, b, c)
        if area > 0:
            areas.append(area)
            valid_faces.append((i, j, k))

    if not valid_faces:
        return np.empty((0, 3), dtype=float)

    areas = np.asarray(areas, dtype=float)
    probs = areas / np.sum(areas)
    counts = rng.multinomial(n_samples, probs)

    chunks = []
    for count, (i, j, k) in zip(counts, valid_faces):
        if count > 0:
            chunks.append(sample_triangle_uniform(vertices[i], vertices[j], vertices[k], count, rng))

    if not chunks:
        return np.empty((0, 3), dtype=float)

    return np.vstack(chunks)


def sample_circle(center, radius, u, v, n):
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = center[:, None] + radius * (u[:, None] * np.cos(angles) + v[:, None] * np.sin(angles))
    return pts.T


def sample_cylinder_surface(cylinder: Cylinder, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sample the cylinder side + top/bottom rims approximately uniformly enough
    for benchmarking baseline speed.
    """
    u, v = cylinder.get_circle_basis()
    bottom = cylinder.get_bottom_center()
    top = cylinder.get_top_center()

    # Allocate samples between side and two rims
    n_side = max(int(n_samples * 0.8), 1)
    n_ring_each = max((n_samples - n_side) // 2, 1)

    # Side sampling
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_side)
    heights = rng.uniform(-0.5 * cylinder.height, 0.5 * cylinder.height, size=n_side)
    side_pts = (
        cylinder.center[None, :]
        + np.outer(heights, cylinder.axis)
        + cylinder.radius * (
            np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)
        )
    )

    # Rims
    bottom_pts = sample_circle(bottom, cylinder.radius, u, v, n_ring_each)
    top_pts = sample_circle(top, cylinder.radius, u, v, n_ring_each)

    return np.vstack([side_pts, bottom_pts, top_pts])


def cuboid_surface_triangles(cuboid: Cuboid):
    vertices = cuboid.get_vertices()

    quad_faces = [
        (0, 1, 3, 2),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 3, 7, 5),
    ]

    tri_faces = []
    for a, b, c, d in quad_faces:
        tri_faces.append((a, b, c))
        tri_faces.append((a, c, d))

    return vertices, tri_faces


def prism_surface_triangles(prism: Prism):
    vertices = prism.get_vertices()
    n = prism.n_sides
    tri_faces = []

    for i in range(1, n - 1):
        tri_faces.append((0, i + 1, i))

    top0 = n
    for i in range(1, n - 1):
        tri_faces.append((top0, top0 + i, top0 + i + 1))

    for i in range(n):
        j = (i + 1) % n
        bi, bj = i, j
        ti, tj = n + i, n + j
        tri_faces.append((bi, bj, tj))
        tri_faces.append((bi, tj, ti))

    return vertices, tri_faces


def frustum_surface_triangles(frustum: Frustum):
    vertices = frustum.get_vertices()
    n = frustum.n_sides
    tri_faces = []

    for i in range(1, n - 1):
        tri_faces.append((0, i + 1, i))

    top0 = n
    for i in range(1, n - 1):
        tri_faces.append((top0, top0 + i, top0 + i + 1))

    for i in range(n):
        j = (i + 1) % n
        bi, bj = i, j
        ti, tj = n + i, n + j
        tri_faces.append((bi, bj, tj))
        tri_faces.append((bi, tj, ti))

    return vertices, tri_faces


def convex_body_surface_triangles(body: ConvexBody):
    from scipy.spatial import ConvexHull
    vertices = body.get_vertices()
    hull = ConvexHull(vertices)
    tri_faces = [tuple(face) for face in hull.simplices]
    return vertices, tri_faces


def sample_cuboid_surface(cuboid: Cuboid, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    vertices, tri_faces = cuboid_surface_triangles(cuboid)
    return sample_triangulated_surface(vertices, tri_faces, n_samples, rng)


def sample_prism_surface(prism: Prism, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    vertices, tri_faces = prism_surface_triangles(prism)
    return sample_triangulated_surface(vertices, tri_faces, n_samples, rng)


def sample_frustum_surface(frustum: Frustum, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    vertices, tri_faces = frustum_surface_triangles(frustum)
    return sample_triangulated_surface(vertices, tri_faces, n_samples, rng)


def sample_convex_body_surface(body: ConvexBody, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    vertices, tri_faces = convex_body_surface_triangles(body)
    return sample_triangulated_surface(vertices, tri_faces, n_samples, rng)


# ---------------------------------------------------------------------
# Baseline methods
# ---------------------------------------------------------------------
def sampling_occlusion_cylinder(observer, sphere, body, n_samples, rng):
    pts = sample_cylinder_surface(body, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


def sampling_occlusion_cuboid(observer, sphere, body, n_samples, rng):
    pts = sample_cuboid_surface(body, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


def sampling_occlusion_prism(observer, sphere, body, n_samples, rng):
    pts = sample_prism_surface(body, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


def sampling_occlusion_frustum(observer, sphere, body, n_samples, rng):
    pts = sample_frustum_surface(body, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


def sampling_occlusion_convex_body(observer, sphere, body, n_samples, rng):
    pts = sample_convex_body_surface(body, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


# ---------------------------------------------------------------------
# Benchmark core
# ---------------------------------------------------------------------
def time_function(func, *args, repeats=1, **kwargs):
    t0 = time.perf_counter()
    out = None
    for _ in range(repeats):
        out = func(*args, **kwargs)
    t1 = time.perf_counter()
    return (t1 - t0) / repeats, out


def benchmark_geometry(
    geom_name: str,
    body_generator,
    sampling_func,
    rng_seed: int = 1234,
    n_scenes: int = 1000,
    sampling_levels=(100, 500, 1000, 5000, 10000),
):
    rng = np.random.default_rng(rng_seed)

    # Pre-generate scenes for fairness
    scenes = []
    for _ in range(n_scenes):
        observer, sphere = generate_random_observer_sphere(rng)
        body = body_generator(rng)
        scenes.append((observer, sphere, body))

    # Analytical timing
    analytical_times = []
    for observer, sphere, body in scenes:
        dt, _ = time_function(is_fully_occluded, observer, sphere, body, repeats=1)
        analytical_times.append(dt)

    analytical_times = np.array(analytical_times, dtype=float)

    results = {
        "geometry": geom_name,
        "analytical_mean_ms": 1000.0 * np.mean(analytical_times),
        "analytical_median_ms": 1000.0 * np.median(analytical_times),
        "analytical_p95_ms": 1000.0 * np.percentile(analytical_times, 95),
        "sampling": [],
    }

    # Sampling baseline timing for multiple densities
    for n_samples in sampling_levels:
        local_rng = np.random.default_rng(rng_seed + n_samples + hash(geom_name) % 100000)

        sampling_times = []
        for observer, sphere, body in scenes:
            dt, _ = time_function(
                sampling_func, observer, sphere, body, n_samples, local_rng, repeats=1
            )
            sampling_times.append(dt)

        sampling_times = np.array(sampling_times, dtype=float)

        results["sampling"].append({
            "n_samples": int(n_samples),
            "mean_ms": 1000.0 * np.mean(sampling_times),
            "median_ms": 1000.0 * np.median(sampling_times),
            "p95_ms": 1000.0 * np.percentile(sampling_times, 95),
            "speedup_vs_analytic_mean": float(np.mean(sampling_times) / np.mean(analytical_times)),
        })

    return results


# ---------------------------------------------------------------------
# Plotting / saving
# ---------------------------------------------------------------------
def save_csv(all_results, out_csv):
    rows = []
    for r in all_results:
        geom = r["geometry"]
        rows.append({
            "geometry": geom,
            "method": "analytic",
            "n_samples": 0,
            "mean_ms": r["analytical_mean_ms"],
            "median_ms": r["analytical_median_ms"],
            "p95_ms": r["analytical_p95_ms"],
            "speedup_vs_analytic_mean": 1.0,
        })
        for s in r["sampling"]:
            rows.append({
                "geometry": geom,
                "method": "sampling",
                "n_samples": s["n_samples"],
                "mean_ms": s["mean_ms"],
                "median_ms": s["median_ms"],
                "p95_ms": s["p95_ms"],
                "speedup_vs_analytic_mean": s["speedup_vs_analytic_mean"],
            })

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "geometry",
                "method",
                "n_samples",
                "mean_ms",
                "median_ms",
                "p95_ms",
                "speedup_vs_analytic_mean",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_mean_time(all_results, out_png):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, r in zip(axes, all_results):
        geom = r["geometry"]
        xs = [item["n_samples"] for item in r["sampling"]]
        ys = [item["mean_ms"] for item in r["sampling"]]
        analytic_y = r["analytical_mean_ms"]

        ax.plot(xs, ys, marker="o", label="Sampling baseline")
        ax.axhline(analytic_y, color="red", linestyle="--", label="Analytical")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(geom)
        ax.set_xlabel("Number of surface samples")
        ax.set_ylabel("Mean time per query (ms)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    # hide extra subplot if any
    for i in range(len(all_results), len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_speedup(all_results, out_png):
    plt.figure(figsize=(10, 6))

    for r in all_results:
        geom = r["geometry"]
        xs = [item["n_samples"] for item in r["sampling"]]
        ys = [item["speedup_vs_analytic_mean"] for item in r["sampling"]]
        plt.plot(xs, ys, marker="o", label=geom)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of surface samples")
    plt.ylabel("Speedup over analytical method")
    plt.title("Sampling baseline slowdown relative to analytical occlusion")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def print_summary(all_results):
    print("\n" + "=" * 90)
    print("SPEED BENCHMARK SUMMARY")
    print("=" * 90)
    for r in all_results:
        print(f"\n[{r['geometry']}]")
        print(
            f"  Analytical: mean={r['analytical_mean_ms']:.6f} ms, "
            f"median={r['analytical_median_ms']:.6f} ms, "
            f"p95={r['analytical_p95_ms']:.6f} ms"
        )
        for s in r["sampling"]:
            print(
                f"  Sampling n={s['n_samples']:6d}: "
                f"mean={s['mean_ms']:.6f} ms, "
                f"median={s['median_ms']:.6f} ms, "
                f"p95={s['p95_ms']:.6f} ms, "
                f"speedup={s['speedup_vs_analytic_mean']:.2f}x"
            )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    # For paper-ready runs:
    #   n_scenes=5000 or 10000
    # For quick local test:
    #   n_scenes=500
    n_scenes = 2000
    sampling_levels = (100, 500, 1000, 5000, 10000)

    all_results = []

    configs = [
        ("Cylinder", generate_random_cylinder, sampling_occlusion_cylinder),
        ("Cuboid", generate_random_cuboid, sampling_occlusion_cuboid),
        ("Prism", generate_random_prism, sampling_occlusion_prism),
        ("Frustum", generate_random_frustum, sampling_occlusion_frustum),
        ("ConvexBody", generate_random_convex_body, sampling_occlusion_convex_body),
    ]

    for geom_name, body_generator, sampling_func in configs:
        print(f"Running benchmark for {geom_name} ...")
        result = benchmark_geometry(
            geom_name=geom_name,
            body_generator=body_generator,
            sampling_func=sampling_func,
            rng_seed=20250313,
            n_scenes=n_scenes,
            sampling_levels=sampling_levels,
        )
        all_results.append(result)

    print_summary(all_results)

    csv_path = os.path.join(OUT_DIR, "speed_benchmark.csv")
    fig1_path = os.path.join(OUT_DIR, "speed_mean_time.png")
    fig2_path = os.path.join(OUT_DIR, "speedup_vs_sampling.png")

    save_csv(all_results, csv_path)
    plot_mean_time(all_results, fig1_path)
    plot_speedup(all_results, fig2_path)

    print("\nSaved:")
    print(f"  CSV : {csv_path}")
    print(f"  Fig1: {fig1_path}")
    print(f"  Fig2: {fig2_path}")


if __name__ == "__main__":
    main()