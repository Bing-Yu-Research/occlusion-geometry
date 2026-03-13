# General Convex Body Occlusion

## Problem Statement

Given:
- Observer at point A
- Spherical occluder with center C and radius R
- Convex body B

Determine if B is fully occluded by the sphere from the observer's viewpoint.

## Shadow Cone Criterion

For any convex body B to be fully occluded by sphere S from observer A:

**B is fully occluded ⟺ B is completely contained within the shadow cone (umbra) formed by A and S**

## Convex Body Representations

### 1. Vertex Enumeration

For a convex polyhedron (cuboid, prism, frustum, etc.), the body is completely determined by its vertices.

**Theorem**: A convex polyhedron is inside a convex cone ⟺ all vertices are inside the cone.

**Proof**: 
- If all vertices are inside the cone, any point in the polyhedron is a convex combination of vertices
- Since the cone is convex, all convex combinations of interior points are also inside
- Therefore, the entire polyhedron is inside

**Algorithm**:
1. Transform to aligned frame
2. Compute shadow cone parameters
3. For each vertex:
   - Check if vertex is inside cone (angle ≤ half-angle)
4. Also perform depth check (body must be on far side of sphere)

**Complexity**: O(V) where V is the number of vertices

### 2. Support Function Method

For a general convex body (possibly with curved surfaces), we can use the support function.

**Support Function**: h(n) = max{x · n : x ∈ B}

The support function gives the farthest point in direction n.

**Algorithm**:
1. Sample directions on the unit sphere
2. For each direction, get support point
3. Check if support point is inside cone
4. If all support points are inside, the body is inside

**Note**: This is a sampling-based approach and may miss features between samples. For exact判定, vertex enumeration is preferred when possible.

## Depth Check

An additional necessary condition for occlusion is that the body must be on the far side of the sphere relative to the observer.

**Condition**: For all points P on the body:
```
(AP - AC) · AC ≥ 0
```

where AC is the vector from observer to sphere center.

This ensures the body is behind the sphere, not in front of it.

## Special Cases

### Cylinders

Cylinders have circular edges. Instead of sampling points on the circle, we use the exact quartic method described in cylinder_derivation.md.

### Cones

Cones have:
- One apex point (easy to check)
- One circular base (use quartic method)

### Spheres

For a sphere to be inside a cone, we check the tangent cone from the apex to the sphere.

## Implementation Notes

### Coordinate Transformation

All判定 are performed in an aligned coordinate system where:
- Observer is at origin
- Sphere center is on negative z-axis
- Cone axis is [0, 0, -1]

This simplifies calculations and improves numerical stability.

### Numerical Tolerance

Due to floating-point arithmetic, we use tolerance ε = 1e-10 for:
- Point-in-cone checks
- Root verification
- Angle comparisons

### Degenerate Cases

1. **Observer inside sphere**: Everything is occluded
2. **Body intersects sphere**: Not fully occluded
3. **Body behind observer**: Not occluded
4. **Zero-sized body**: Trivially occluded if inside cone

## Performance Comparison

| Geometry | Method | Time Complexity |
|----------|--------|-----------------|
| Cylinder | Quartic | O(1) |
| Cone | Apex + Quartic | O(1) |
| Cuboid | 8 vertices | O(1) |
| Prism (N sides) | 2N vertices | O(N) |
| Frustum (N sides) | 2N vertices | O(N) |
| Generic convex | V vertices | O(V) |

## References

See cylinder_derivation.md for detailed derivation of the quartic method.
