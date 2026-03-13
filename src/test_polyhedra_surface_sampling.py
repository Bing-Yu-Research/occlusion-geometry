"""
Direct executable validation script for polyhedral occlusion correctness.

This script compares the library's analytical occlusion result against
an independent dense whole-surface sampling reference for:

- Cuboid
- Prism
- Frustum
- ConvexBody (constructed from polyhedral vertices)

Reference oracle:
    Sample many points across the entire surface of the body, and test whether
    every observer-to-sample segment intersects the occluding sphere.

Run:
    python validate_polyhedra_surface_sampling.py
"""

import os
import sys
import time
import numpy as np

# Adjust import path if needed
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from occlusion_geometry import (
    Point,
    Sphere,
    Cuboid,
    Prism,
    Frustum,
    ConvexBody,
    is_fully_occluded,
)


# ============================================================
# Basic utilities
# ============================================================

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
    """
    Segment-sphere intersection:
        p(t) = p0 + t (p1-p0), t in [0,1]
    """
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


# ============================================================
# Surface sampling helpers
# ============================================================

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


# ============================================================
# Geometry-specific surface triangulation
# ============================================================

def cuboid_surface_triangles(cuboid: Cuboid):
    vertices = cuboid.get_vertices()

    # Vertex order from provided Cuboid.get_vertices():
    # 0: (-,-,-)
    # 1: (+,-,-)
    # 2: (-,+,-)
    # 3: (+,+,-)
    # 4: (-,-,+)
    # 5: (+,-,+)
    # 6: (-,+,+)
    # 7: (+,+,+)

    quad_faces = [
        (0, 1, 3, 2),  # bottom-like
        (4, 5, 7, 6),  # top-like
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

    # bottom face
    for i in range(1, n - 1):
        tri_faces.append((0, i + 1, i))

    # top face
    top0 = n
    for i in range(1, n - 1):
        tri_faces.append((top0, top0 + i, top0 + i + 1))

    # side faces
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

    # bottom face
    for i in range(1, n - 1):
        tri_faces.append((0, i + 1, i))

    # top face
    top0 = n
    for i in range(1, n - 1):
        tri_faces.append((top0, top0 + i, top0 + i + 1))

    # side faces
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


# ============================================================
# Sampling wrappers
# ============================================================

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


# ============================================================
# Reference evaluators
# ============================================================

def reference_occlusion_cuboid(observer, sphere, cuboid, n_samples, rng):
    pts = sample_cuboid_surface(cuboid, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


def reference_occlusion_prism(observer, sphere, prism, n_samples, rng):
    pts = sample_prism_surface(prism, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


def reference_occlusion_frustum(observer, sphere, frustum, n_samples, rng):
    pts = sample_frustum_surface(frustum, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


def reference_occlusion_convex_body(observer, sphere, body, n_samples, rng):
    pts = sample_convex_body_surface(body, n_samples, rng)
    return all_sampled_points_occluded(observer.position, sphere.center, sphere.radius, pts)


# ============================================================
# Random instance generators
# ============================================================

def generate_random_observer_sphere(rng: np.random.Generator):
    observer = rng.normal(0.0, 20.0, size=3)

    while True:
        sphere_center = observer + rng.normal(0.0, 15.0, size=3)
        sphere_radius = rng.uniform(1.0, 6.0)
        if np.linalg.norm(sphere_center - observer) > 1.5 * sphere_radius:
            break

    return Point(observer), Sphere(sphere_center, sphere_radius)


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
    # To keep surface sampling trustworthy, build ConvexBody from known polyhedra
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


# ============================================================
# Reporting
# ============================================================

def scene_to_string(observer, sphere, body):
    return (
        f"observer={observer.position.tolist()}, "
        f"sphere_center={sphere.center.tolist()}, sphere_radius={sphere.radius}, "
        f"body={repr(body)}"
    )


def run_random_validation(
    name: str,
    body_generator,
    reference_func,
    rng: np.random.Generator,
    n_tests: int = 100,
    n_samples: int = 20000,
    refine_samples: int = 100000,
):
    print(f"\n{'=' * 80}")
    print(f"Running validation for {name}")
    print(f"n_tests={n_tests}, n_samples={n_samples}, refine_samples={refine_samples}")
    print(f"{'=' * 80}")

    n_ok = 0
    n_mismatch = 0
    n_exception = 0
    mismatches = []

    t0 = time.time()

    for i in range(n_tests):
        observer, sphere = generate_random_observer_sphere(rng)
        body = body_generator(rng)

        try:
            analytical = is_fully_occluded(observer, sphere, body)
        except Exception as e:
            n_exception += 1
            mismatches.append({
                "index": i,
                "type": "analytical_exception",
                "exception": repr(e),
                "scene": scene_to_string(observer, sphere, body),
            })
            continue

        reference = reference_func(observer, sphere, body, n_samples, rng)

        if analytical != reference:
            # Refine before declaring mismatch
            reference_refined = reference_func(observer, sphere, body, refine_samples, rng)
            if analytical != reference_refined:
                n_mismatch += 1
                mismatches.append({
                    "index": i,
                    "type": "mismatch",
                    "analytical": analytical,
                    "reference": reference_refined,
                    "scene": scene_to_string(observer, sphere, body),
                })
            else:
                n_ok += 1
        else:
            n_ok += 1

        if (i + 1) % 10 == 0:
            print(f"[{name}] progress: {i + 1}/{n_tests}")

    elapsed = time.time() - t0

    print(f"\n{name} summary:")
    print(f"  OK         : {n_ok}")
    print(f"  Mismatch   : {n_mismatch}")
    print(f"  Exceptions : {n_exception}")
    print(f"  Time       : {elapsed:.2f} s")

    if mismatches:
        print(f"\nFirst {min(10, len(mismatches))} issues:")
        for item in mismatches[:10]:
            print("-" * 60)
            for k, v in item.items():
                print(f"{k}: {v}")

    return {
        "name": name,
        "ok": n_ok,
        "mismatch": n_mismatch,
        "exception": n_exception,
        "elapsed": elapsed,
        "issues": mismatches,
    }


# ============================================================
# Adversarial tests
# ============================================================

def run_adversarial_cases():
    print(f"\n{'=' * 80}")
    print("Running adversarial front-of-sphere cases")
    print(f"{'=' * 80}")

    rng = np.random.default_rng(12345)

    observer = Point([0.0, 0.0, 0.0])
    sphere = Sphere([0.0, 0.0, -10.0], 5.0)

    cases = []

    cuboid = Cuboid.from_center_size(center=[0.0, 0.0, -2.0], size=[0.5, 0.5, 0.5])
    cases.append(("cuboid_front", cuboid, reference_occlusion_cuboid))

    prism = Prism(center=[0.0, 0.0, -2.0], axis=[0.0, 0.0, 1.0], n_sides=6, circumradius=0.4, height=0.6)
    cases.append(("prism_front", prism, reference_occlusion_prism))

    frustum = Frustum(
        bottom_center=[0.0, 0.0, -2.5],
        top_center=[0.0, 0.0, -1.5],
        bottom_radius=0.4,
        top_radius=0.2,
        n_sides=6,
    )
    cases.append(("frustum_front", frustum, reference_occlusion_frustum))

    cuboid_behind = Cuboid.from_center_size(center=[0.0, 0.0, -18.0], size=[1.0, 1.0, 1.0])
    cases.append(("cuboid_behind_inside", cuboid_behind, reference_occlusion_cuboid))

    for name, body, ref_func in cases:
        analytical = is_fully_occluded(observer, sphere, body)
        reference = ref_func(observer, sphere, body, 100000, rng)
        print(f"{name:24s} analytical={analytical:<5} reference={reference:<5}  body={body}")


# ============================================================
# Main
# ============================================================

def main():
    rng = np.random.default_rng(20250313)

    # You can tune these numbers:
    # quick smoke:
    #   n_tests=30, n_samples=10000, refine_samples=50000
    #
    # stronger validation:
    #   n_tests=100, n_samples=20000, refine_samples=100000
    #
    # very heavy:
    #   n_tests=300, n_samples=50000, refine_samples=200000

    run_adversarial_cases()

    results = []
    results.append(run_random_validation(
        name="Cuboid",
        body_generator=generate_random_cuboid,
        reference_func=reference_occlusion_cuboid,
        rng=rng,
        n_tests=100000,
        n_samples=2000,
        refine_samples=10000,
    ))

    results.append(run_random_validation(
        name="Prism",
        body_generator=generate_random_prism,
        reference_func=reference_occlusion_prism,
        rng=rng,
        n_tests=100000,
        n_samples=2000,
        refine_samples=10000,
    ))

    results.append(run_random_validation(
        name="Frustum",
        body_generator=generate_random_frustum,
        reference_func=reference_occlusion_frustum,
        rng=rng,
        n_tests=100000,
        n_samples=2000,
        refine_samples=10000,
    ))

    results.append(run_random_validation(
        name="ConvexBody",
        body_generator=generate_random_convex_body,
        reference_func=reference_occlusion_convex_body,
        rng=rng,
        n_tests=100000,
        n_samples=2000,
        refine_samples=10000,
    ))

    print(f"\n{'=' * 80}")
    print("FINAL SUMMARY")
    print(f"{'=' * 80}")
    for r in results:
        print(
            f"{r['name']:12s} | ok={r['ok']:4d} | mismatch={r['mismatch']:4d} | "
            f"exception={r['exception']:4d} | time={r['elapsed']:.2f}s"
        )


if __name__ == "__main__":
    main()