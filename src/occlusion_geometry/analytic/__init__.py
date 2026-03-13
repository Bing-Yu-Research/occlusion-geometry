"""
Analytical occlusion判定 for various convex geometries.
"""
from .cylinder_occlusion import is_cylinder_occluded, check_circle_in_cone
from .cone_body_occlusion import is_cone_body_occluded
from .cuboid_occlusion import is_cuboid_occluded
from .prism_occlusion import is_prism_occluded
from .frustum_occlusion import is_frustum_occluded
from .convex_body_occlusion import is_convex_body_occluded

__all__ = [
    "is_cylinder_occluded",
    "check_circle_in_cone",
    "is_cone_body_occluded",
    "is_cuboid_occluded",
    "is_prism_occluded",
    "is_frustum_occluded",
    "is_convex_body_occluded",
]
