"""
Adversarial speed and accuracy benchmark for occlusion-geometry.

This benchmark focuses on hard near-boundary cylinder cases, where the target
cylinder is placed very close to the shadow cone boundary. Such cases are
particularly challenging for sampling-based methods and conservative envelopes.

Compared methods:
1. Analytical
2. Sampling-100
3. Sampling-1000
4. Sampling-10000
5. BoundingSphere
6. AABB-VertexCheck

Run:
    python benchmarks/bench_speed_adversarial.py

Optional:
    python benchmarks/bench_speed_adversarial.py --n_cases_per_margin 500 --seed 42
"""

import os
import sys
import time
import math
import argparse
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np


# ---------------------------------------------------------------------
# Import project
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from occlusion_geometry import Point, Sphere, Cylinder, is_fully_occluded


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def normalize(v: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(-1)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError("Cannot normalize zero vector")
    return v / n


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    return normalize(rng.normal(size=3))


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    M = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(M)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def build_orthonormal_basis_from_axis(axis: np.ndarray):
    axis = normalize(axis)
    if abs(axis[2]) < 0.9:
        temp = np.array([0.0, 0.0, 1.0])
    else:
        temp = np.array([1.0, 0.0, 0.0])
    u = np.cross(temp, axis)
    u = normalize(u)
    v = np.cross(axis, u)
    v = normalize(v)
    return u, v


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


# ---------------------------------------------------------------------
# Cylinder surface sampling baseline
# ---------------------------------------------------------------------
def sample_cylinder_surface(cylinder: Cylinder, n_samples: int) -> np.ndarray:
    center = cylinder.center
    axis = cylinder.axis
    radius = cylinder.radius
    height = cylinder.height

    top_center = cylinder.get_top_center()
    bottom_center = cylinder.get_bottom_center()
    u, v = cylinder.get_circle_basis()

    lateral_area = 2.0 * np.pi * radius * height
    cap_area = np.pi * radius * radius
    total_area = lateral_area + 2.0 * cap_area

    n_lateral = max(1, int(round(n_samples * lateral_area / total_area)))
    n_top = max(1, int(round(n_samples * cap_area / total_area)))
    n_bottom = max(1, n_samples - n_lateral - n_top)

    theta = np.linspace(0.0, 2.0 * np.pi, n_lateral, endpoint=False)
    z = np.linspace(-height / 2.0, height / 2.0, n_lateral)

    lateral_pts = []
    for t, zz in zip(theta, z):
        ring = radius * (np.cos(t) * u + np.sin(t) * v)
        p = center + zz * axis + ring
        lateral_pts.append(p)
    lateral_pts = np.asarray(lateral_pts, dtype=float)

    n_top_r = max(1, int(np.sqrt(n_top)))
    n_top_a = max(1, n_top // n_top_r)
    top_pts = []
    for i in range(n_top_r):
        rr = radius * np.sqrt((i + 0.5) / n_top_r)
        for j in range(n_top_a):
            ang = 2.0 * np.pi * j / n_top_a
            top_pts.append(top_center + rr * (np.cos(ang) * u + np.sin(ang) * v))
    top_pts = np.asarray(top_pts[:n_top], dtype=float) if len(top_pts) > 0 else np.empty((0, 3))

    n_bot_r = max(1, int(np.sqrt(n_bottom)))
    n_bot_a = max(1, n_bottom // n_bot_r)
    bottom_pts = []
    for i in range(n_bot_r):
        rr = radius * np.sqrt((i + 0.5) / n_bot_r)
        for j in range(n_bot_a):
            ang = 2.0 * np.pi * j / n_bot_a
            bottom_pts.append(bottom_center + rr * (np.cos(ang) * u + np.sin(ang) * v))
    bottom_pts = np.asarray(bottom_pts[:n_bottom], dtype=float) if len(bottom_pts) > 0 else np.empty((0, 3))

    # Edge reinforcement for difficult cases
    n_edge = max(32, n_samples // 10)
    edge_angles = np.linspace(0.0, 2.0 * np.pi, n_edge, endpoint=False)
    top_edge = np.array([
        top_center + radius * (np.cos(a) * u + np.sin(a) * v)
        for a in edge_angles
    ])
    bottom_edge = np.array([
        bottom_center + radius * (np.cos(a) * u + np.sin(a) * v)
        for a in edge_angles
    ])

    pts = [arr for arr in [lateral_pts, top_pts, bottom_pts, top_edge, bottom_edge] if len(arr) > 0]
    return np.vstack(pts)


def method_sampling(observer: Point, sphere: Sphere, cylinder: Cylinder, n_samples: int) -> bool:
    pts = sample_cylinder_surface(cylinder, n_samples)
    obs = observer.position
    sc = sphere.center
    sr = sphere.radius

    for p in pts:
        if not segment_intersects_sphere(obs, p, sc, sr):
            return False
    return True


# ---------------------------------------------------------------------
# Conservative baselines
# ---------------------------------------------------------------------
def method_bounding_sphere(observer: Point, sphere: Sphere, cylinder: Cylinder) -> bool:
    obs = observer.position
    sphere_center = sphere.center
    sphere_radius = sphere.radius

    cyl_center = cylinder.center
    cyl_radius = cylinder.radius
    cyl_height = cylinder.height

    vec = sphere_center - obs
    dist = np.linalg.norm(vec)
    if dist <= sphere_radius:
        return True

    axis = vec / dist
    cone_half_angle = math.asin(min(1.0, sphere_radius / dist))

    body_center = cyl_center
    body_radius = math.sqrt(cyl_radius * cyl_radius + (0.5 * cyl_height) ** 2)

    vc = body_center - obs
    d = np.linalg.norm(vc)
    if d < 1e-12:
        return False

    if np.dot(vc, axis) < dist:
        return False

    if d <= body_radius:
        return False

    center_angle = math.acos(np.clip(np.dot(vc, axis) / d, -1.0, 1.0))
    spread = math.asin(min(1.0, body_radius / d))

    return (center_angle + spread) <= cone_half_angle + 1e-12


def get_cylinder_aabb_vertices(cylinder: Cylinder) -> np.ndarray:
    center = cylinder.center
    axis = cylinder.axis
    radius = cylinder.radius
    height = cylinder.height

    extents = np.zeros(3)
    for i in range(3):
        ai = axis[i]
        extents[i] = abs(0.5 * height * ai) + radius * np.sqrt(max(0.0, 1.0 - ai * ai))

    mins = center - extents
    maxs = center + extents

    verts = np.array([
        [mins[0], mins[1], mins[2]],
        [mins[0], mins[1], maxs[2]],
        [mins[0], maxs[1], mins[2]],
        [mins[0], maxs[1], maxs[2]],
        [maxs[0], mins[1], mins[2]],
        [maxs[0], mins[1], maxs[2]],
        [maxs[0], maxs[1], mins[2]],
        [maxs[0], maxs[1], maxs[2]],
    ], dtype=float)
    return verts


def method_aabb_vertex_check(observer: Point, sphere: Sphere, cylinder: Cylinder) -> bool:
    obs = observer.position
    sc = sphere.center
    sr = sphere.radius

    verts = get_cylinder_aabb_vertices(cylinder)
    for v in verts:
        if not segment_intersects_sphere(obs, v, sc, sr):
            return False
    return True


# ---------------------------------------------------------------------
# Adversarial case generation
# ---------------------------------------------------------------------
@dataclass
class AdversarialCase:
    observer: Point
    sphere: Sphere
    cylinder: Cylinder
    margin: float


def generate_near_tangent_case(rng: np.random.Generator, margin: float) -> AdversarialCase:
    """
    Generate a difficult cylinder case near the cone boundary.

    margin > 0 : slightly inside the cone
    margin < 0 : slightly outside the cone

    Construction idea:
    1. Fix observer at origin.
    2. Put the sphere center on negative z-axis.
    3. Select a cylinder center depth z < 0.
    4. Compute the cone radius at that depth.
    5. Place the cylinder so that its "effective transverse extent" is almost tangent
       to the cone boundary, up to the given margin.
    6. Randomize the azimuth and cylinder orientation slightly / substantially.
    """
    observer = Point(np.array([0.0, 0.0, 0.0]))

    # Sphere geometry
    sphere_distance = rng.uniform(8.0, 20.0)
    sphere_radius = rng.uniform(2.0, min(6.0, 0.45 * sphere_distance))
    sphere = Sphere(np.array([0.0, 0.0, -sphere_distance]), sphere_radius)

    # Cone half-angle
    half_angle = math.asin(sphere_radius / sphere_distance)
    tan_half_angle = math.tan(half_angle)

    # Cylinder dimensions
    cyl_radius = rng.uniform(0.2, 2.0)
    cyl_height = rng.uniform(0.5, 8.0)

    # Put cylinder significantly behind sphere, to make a legitimate occlusion setting
    depth = rng.uniform(1.5 * sphere_distance, 6.0 * sphere_distance)
    zc = -depth

    # Cylinder axis: generate a nontrivial tilt
    axis = random_unit_vector(rng)
    # Avoid too-perfect alignment all the time
    if abs(axis[2]) > 0.98:
        axis = normalize(axis + np.array([0.2, -0.1, 0.0]))

    # Effective maximum radial reach in the xy projection:
    # a conservative approximation of how much the cylinder extends away from its center
    # in the transverse plane of the cone axis.
    #
    # For benchmark generation, we intentionally use an approximate transverse extent to
    # generate hard near-boundary samples, not to define truth.
    transverse_axis_component = np.linalg.norm(axis[:2])
    effective_extent = cyl_radius + 0.5 * cyl_height * transverse_axis_component

    cone_radius_at_depth = depth * tan_half_angle

    # The "just tangent" placement according to approximate effective extent:
    radial_center = cone_radius_at_depth - effective_extent - margin

    # Add tiny random perturbation to avoid over-symmetric situations
    radial_center += rng.normal(0.0, abs(margin) * 0.1 + 1e-6)

    # Random azimuth around cone axis
    az = rng.uniform(0.0, 2.0 * np.pi)
    x = radial_center * np.cos(az)
    y = radial_center * np.sin(az)
    center = np.array([x, y, zc], dtype=float)

    cylinder = Cylinder(center=center, axis=axis, radius=cyl_radius, height=cyl_height)

    return AdversarialCase(
        observer=observer,
        sphere=sphere,
        cylinder=cylinder,
        margin=margin,
    )


def generate_adversarial_cases(
    margins: List[float],
    n_cases_per_margin: int,
    seed: int,
) -> List[AdversarialCase]:
    rng = np.random.default_rng(seed)
    cases = []
    for m in margins:
        for _ in range(n_cases_per_margin):
            cases.append(generate_near_tangent_case(rng, m))
    return cases


# ---------------------------------------------------------------------
# Benchmark methods
# ---------------------------------------------------------------------
def method_analytical(case: AdversarialCase) -> bool:
    return is_fully_occluded(case.observer, case.sphere, case.cylinder)


def method_sampling_100(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 100)

def method_sampling_200(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 200)

def method_sampling_300(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 300)

def method_sampling_500(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 500)

def method_sampling_800(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 800)

def method_sampling_1000(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 1000)

def method_sampling_1500(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 1000)

def method_sampling_2000(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 1000)

def method_sampling_10000(case: AdversarialCase) -> bool:
    return method_sampling(case.observer, case.sphere, case.cylinder, 10000)


def method_bound_sphere(case: AdversarialCase) -> bool:
    return method_bounding_sphere(case.observer, case.sphere, case.cylinder)


def method_aabb(case: AdversarialCase) -> bool:
    return method_aabb_vertex_check(case.observer, case.sphere, case.cylinder)


# ---------------------------------------------------------------------
# Benchmark engine
# ---------------------------------------------------------------------
def benchmark_method(
    cases: List[AdversarialCase],
    method_name: str,
    method_func: Callable[[AdversarialCase], bool],
    reference_results: np.ndarray = None,
) -> Dict:
    results = np.empty(len(cases), dtype=bool)

    t0 = time.perf_counter()
    for i, case in enumerate(cases):
        results[i] = method_func(case)
    elapsed = time.perf_counter() - t0

    out = {
        "method": method_name,
        "n_cases": len(cases),
        "elapsed_sec": elapsed,
        "avg_ms_per_query": elapsed / len(cases) * 1000.0,
        "qps": len(cases) / elapsed if elapsed > 0 else float("inf"),
        "results": results,
    }

    if reference_results is not None:
        out["agreement"] = float(np.mean(results == reference_results))
        out["n_mismatch"] = int(np.sum(results != reference_results))

    return out


def per_margin_accuracy(
    cases: List[AdversarialCase],
    method_results: np.ndarray,
    reference_results: np.ndarray,
) -> Dict[float, float]:
    margins = sorted(set(float(c.margin) for c in cases))
    acc = {}
    for m in margins:
        idx = [i for i, c in enumerate(cases) if float(c.margin) == m]
        if len(idx) == 0:
            acc[m] = float("nan")
        else:
            acc[m] = float(np.mean(method_results[idx] == reference_results[idx]))
    return acc


def print_summary(results: List[Dict]):
    print("\n" + "=" * 100)
    print("ADVERSARIAL SPEED BENCHMARK SUMMARY")
    print("=" * 100)
    print(
        f"{'Method':<28} {'Cases':>8} {'Time(s)':>12} {'ms/query':>12} "
        f"{'QPS':>14} {'Agreement':>12} {'Mismatch':>10}"
    )
    print("-" * 100)

    for r in results:
        agreement = f"{100.0 * r['agreement']:.6f}%" if "agreement" in r else "-"
        mismatch = str(r["n_mismatch"]) if "n_mismatch" in r else "-"
        print(
            f"{r['method']:<28} {r['n_cases']:>8d} {r['elapsed_sec']:>12.4f} "
            f"{r['avg_ms_per_query']:>12.6f} {r['qps']:>14.2f} "
            f"{agreement:>12} {mismatch:>10}"
        )

    print("=" * 100)


def print_per_margin_table(
    cases: List[AdversarialCase],
    benchmark_results: List[Dict],
    reference_results: np.ndarray,
):
    margins = sorted(set(float(c.margin) for c in cases))

    print("\n" + "=" * 100)
    print("PER-MARGIN AGREEMENT AGAINST ANALYTICAL")
    print("=" * 100)

    header = f"{'Method':<24}" + "".join([f"{m:>12.1e}" for m in margins])
    print(header)
    print("-" * len(header))

    for r in benchmark_results:
        if r["method"] == "Analytical":
            continue
        acc = per_margin_accuracy(cases, r["results"], reference_results)
        row = f"{r['method']:<24}" + "".join([f"{100.0 * acc[m]:>11.2f}%" for m in margins])
        print(row)

    print("=" * 100)
    print("Margin interpretation:")
    print("  margin > 0 : approximately inside cone")
    print("  margin < 0 : approximately outside cone")
    print("  |margin| small => hardest near-boundary cases")
    print("=" * 100)


def print_speedup(reference: Dict, others: List[Dict]):
    print("\n" + "=" * 100)
    print(f"SPEEDUP RELATIVE TO {reference['method']}")
    print("=" * 100)
    print(f"{'Method':<28} {'Relative Time':>18}")
    print("-" * 100)

    ref_time = reference["elapsed_sec"]
    for r in others:
        rel = r["elapsed_sec"] / ref_time if ref_time > 0 else float("inf")
        print(f"{r['method']:<28} {rel:>17.4f}x")

    print("=" * 100)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Adversarial speed benchmark for occlusion-geometry")
    parser.add_argument("--n_cases_per_margin", type=int, default=5000,
                        help="Number of adversarial cases per margin")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # These margins intentionally sweep from easy to extremely difficult.
    # You can tighten further if needed.
    margins = [
        -1e-1, -1e-2, -1e-3, -1e-4, -1e-5,
         1e-5,  1e-4,  1e-3,  1e-2,  1e-1,
    ]

    print("=" * 100)
    print("Generating adversarial near-boundary cylinder cases...")
    print(f"n_cases_per_margin = {args.n_cases_per_margin}")
    print(f"total_cases = {args.n_cases_per_margin * len(margins)}")
    print(f"seed = {args.seed}")
    print(f"margins = {margins}")
    print("=" * 100)

    cases = generate_adversarial_cases(
        margins=margins,
        n_cases_per_margin=args.n_cases_per_margin,
        seed=args.seed,
    )

    analytical = benchmark_method(
        cases,
        "Analytical",
        method_analytical,
        reference_results=None,
    )
    analytical["agreement"] = 1.0
    analytical["n_mismatch"] = 0
    reference_results = analytical["results"]

    sampling_100 = benchmark_method(
        cases,
        "Sampling-100",
        method_sampling_100,
        reference_results=reference_results,
    )

    sampling_200 = benchmark_method(
        cases,
        "Sampling-200",
        method_sampling_200,
        reference_results=reference_results,
    )

    sampling_300 = benchmark_method(
        cases,
        "Sampling-300",
        method_sampling_300,
        reference_results=reference_results,
    )

    sampling_500 = benchmark_method(
        cases,
        "Sampling-500",
        method_sampling_500,
        reference_results=reference_results,
    )

    sampling_800 = benchmark_method(
        cases,
        "Sampling-800",
        method_sampling_800,
        reference_results=reference_results,
    )

    sampling_1000 = benchmark_method(
        cases,
        "Sampling-1000",
        method_sampling_1000,
        reference_results=reference_results,
    )

    sampling_1500 = benchmark_method(
            cases,
            "Sampling-1500",
            method_sampling_1500,
            reference_results=reference_results,
        )
    
    sampling_2000 = benchmark_method(
            cases,
            "Sampling-2000",
            method_sampling_2000,
            reference_results=reference_results,
        )

    bounding_sphere = benchmark_method(
        cases,
        "BoundingSphere",
        method_bound_sphere,
        reference_results=reference_results,
    )

    aabb = benchmark_method(
        cases,
        "AABB-VertexCheck",
        method_aabb,
        reference_results=reference_results,
    )

    all_results = [
        analytical,
        sampling_100,
        sampling_200,
        sampling_300,
        sampling_500,
        sampling_800,
        sampling_1000,
        sampling_1500,
        sampling_2000,
        bounding_sphere,
        aabb,
    ]

    print_summary(all_results)
    print_per_margin_table(cases, all_results, reference_results)
    print_speedup(analytical, all_results[1:])

    print("\nDone.")


if __name__ == "__main__":
    main()