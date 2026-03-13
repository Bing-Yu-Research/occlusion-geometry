# API Documentation

## Core Functions

### `is_fully_occluded(observer, sphere, body, return_details=False)`

Main entry point for occlusion checking.

**Parameters:**
- `observer`: Observer position (Point, array, or tuple)
- `sphere`: Sphere (Sphere object or (center, radius) tuple)
- `body`: Occluded body (various types supported)
- `return_details`: If True, return additional information

**Returns:**
- If `return_details=False`: Boolean indicating if body is fully occluded
- If `return_details=True`: Tuple of (is_occluded, details_dict)

**Supported Body Types:**
- `Cylinder`: Exact analytical判定 using quartic equation
- `ConeBody`: Apex + base circle check
- `Cuboid`: 8-vertex enumeration
- `Prism`: 2N-vertex enumeration
- `Frustum`: 2N-vertex enumeration
- `ConvexBody`: Vertex enumeration or support function
- `np.ndarray`: Treated as vertices
- `dict`: Type inferred from keys

**Example:**
```python
from occlusion_geometry import Point, Sphere, Cylinder, is_fully_occluded

observer = Point([0, 0, 0])
sphere = Sphere([0, 0, -10], 5)
cylinder = Cylinder([0, 0, -15], [0, 0, 1], 2, 5)

is_occluded = is_fully_occluded(observer, sphere, cylinder)
print(f"Occluded: {is_occluded}")

# With details
is_occluded, details = is_fully_occluded(observer, sphere, cylinder, return_details=True)
print(f"Cone half-angle: {details['cone_half_angle']}")
```

### `batch_check(observer, sphere, bodies, return_details=False)`

Check occlusion for multiple bodies.

**Parameters:**
- `observer`: Observer position
- `sphere`: Sphere
- `bodies`: List of bodies to check
- `return_details`: If True, return details for each body

**Returns:**
- List of results (booleans or tuples)

## Primitives

### Point

```python
Point(position)
```

3D point observer.

**Attributes:**
- `position`: 3D coordinates (numpy array)
- `x`, `y`, `z`: Coordinate accessors

### Sphere

```python
Sphere(center, radius)
```

Spherical occluder.

**Attributes:**
- `center`: 3D center coordinates
- `radius`: Sphere radius (must be positive)

**Methods:**
- `distance_to(point)`: Distance from center to point
- `contains(point)`: Check if point is inside sphere

### Cylinder

```python
Cylinder(center, axis, radius, height)
```

Cylindrical occluded body.

**Attributes:**
- `center`: 3D center coordinates (midpoint of axis)
- `axis`: Unit vector along cylinder axis
- `radius`: Cylinder radius
- `height`: Cylinder height

**Methods:**
- `get_bottom_center()`: Bottom circle center
- `get_top_center()`: Top circle center
- `get_circle_basis()`: Orthonormal basis for circular cross-section
- `get_vertices(n_points)`: Sample vertices on surface

### ConeBody

```python
ConeBody(apex, base_center, base_radius)
```

Conical occluded body.

**Attributes:**
- `apex`: 3D apex coordinates
- `base_center`: Base circle center
- `base_radius`: Base radius
- `height`: Cone height
- `axis`: Unit vector from apex to base

### Cuboid

```python
Cuboid(center, axes, dimensions)
```

Rectangular box.

**Attributes:**
- `center`: 3D center coordinates
- `axes`: 3x3 array of orthonormal edge directions
- `dimensions`: (width, depth, height)

**Class Methods:**
- `from_center_size(center, size)`: Create axis-aligned cuboid

**Methods:**
- `get_vertices()`: Get all 8 vertices
- `get_support(direction)`: Get support point in direction

### Prism

```python
Prism(center, axis, n_sides, circumradius, height)
```

Regular N-sided prism.

**Attributes:**
- `center`: 3D center coordinates
- `axis`: Unit vector along prism axis
- `n_sides`: Number of sides (≥ 3)
- `circumradius`: Distance from center to polygon vertices
- `height`: Prism height

**Methods:**
- `get_vertices()`: Get all 2N vertices
- `get_support(direction)`: Get support point in direction

### Frustum

```python
Frustum(bottom_center, top_center, bottom_radius, top_radius, n_sides)
```

Truncated pyramid/prism.

**Attributes:**
- `bottom_center`: Bottom polygon center
- `top_center`: Top polygon center
- `bottom_radius`: Bottom circumradius
- `top_radius`: Top circumradius
- `n_sides`: Number of sides

**Methods:**
- `get_vertices()`: Get all 2N vertices
- `get_support(direction)`: Get support point in direction

### ConvexBody

```python
ConvexBody(vertices=None, support_func=None)
```

Generic convex body.

**Class Methods:**
- `from_vertices(vertices)`: Create from vertex array
- `from_support_function(support_func)`: Create from support function

## Core Algorithms

### Shadow Cone

```python
from occlusion_geometry import compute_shadow_cone

cone = compute_shadow_cone(observer, sphere_center, sphere_radius)
```

Compute shadow cone (umbra) cast by a spherical occluder.

**Returns:** `ShadowCone` object with attributes:
- `apex`: Cone apex (observer position)
- `axis`: Unit vector along cone axis
- `half_angle`: Cone half-angle in radians
- `sin_half_angle`, `cos_half_angle`: Trigonometric values

**Methods:**
- `contains(point)`: Check if point is inside cone
- `angle_to_point(point)`: Compute angle to point

### Quartic Solver

```python
from occlusion_geometry import solve_quartic

roots = solve_quartic(p4, p3, p2, p1, p0, real_only=True)
```

Solve quartic equation: p₄s⁴ + p₃s³ + p₂s² + p₁s + p₀ = 0

**Parameters:**
- `p4, p3, p2, p1, p0`: Coefficients
- `real_only`: If True, return only real roots

**Returns:** Array of roots

## Coordinate Transformations

```python
from occlusion_geometry.transforms import create_aligned_frame

transformer = create_aligned_frame(observer, sphere_center)

# Transform points
aligned_points = transformer.world_to_aligned(world_points)
world_points = transformer.aligned_to_world(aligned_points)

# Transform directions
aligned_dir = transformer.transform_direction(world_dir)
```

Creates a frame where:
- Observer is at origin
- Sphere center is on negative z-axis
- Cone axis is [0, 0, -1]

## Error Handling

The library raises the following exceptions:

- `ValueError`: Invalid inputs (e.g., zero radius, observer inside sphere)
- `TypeError`: Unsupported body type

## Numerical Tolerance

Default tolerances:
- Point-in-cone check: 1e-10
- Root verification: 1e-6
- Angle comparison: 1e-10

These can be adjusted in function calls where applicable.
