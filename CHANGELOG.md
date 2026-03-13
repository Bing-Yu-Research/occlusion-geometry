# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2025-03-13

### Added

- Initial release of occlusion-geometry library
- Core primitives: Point, Sphere, Cylinder, ConeBody, Cuboid, Prism, Frustum, ConvexBody
- Exact analytical occlusion判定 for cylinders using quartic equation method
- Vertex enumeration method for convex polyhedra (cuboids, prisms, frustums)
- Support function method for generic convex bodies
- Companion matrix eigenvalue method for solving quartic equations
- Coordinate transformation to aligned frame
- Comprehensive test suite with numerical validation
- Performance benchmarks

### Features

- `is_fully_occluded()`: Unified API for occlusion checking
- `batch_check()`: Efficient batch processing
- `compute_shadow_cone()`: Shadow cone computation
- `solve_quartic()`: Quartic equation solver

### Testing

- 55+ unit tests covering all functionality
- Numerical validation against dense ray sampling
- Edge case testing (degenerate configurations)
- Cross-validation between different geometry types

### Documentation

- API documentation
- Mathematical derivation for cylinder criterion
- General convex body判定 theory
- Usage examples

## Future Work

- [ ] GPU acceleration for batch queries
- [ ] Additional geometry types (ellipsoid, torus)
- [ ] Partial occlusion判定
- [ ] Occlusion boundary computation
- [ ] Visualization tools
