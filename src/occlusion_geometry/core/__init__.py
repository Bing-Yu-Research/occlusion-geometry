"""
Core algorithms for occlusion-geometry library.
"""
from .shadow_cone import ShadowCone, compute_shadow_cone
from .quartic_solver import solve_quartic, companion_matrix_roots
from .polynomial_utils import construct_quartic_coefficients, evaluate_polynomial
from .containment import check_containment, is_point_in_cone

__all__ = [
    "ShadowCone",
    "compute_shadow_cone",
    "solve_quartic",
    "companion_matrix_roots",
    "construct_quartic_coefficients",
    "evaluate_polynomial",
    "check_containment",
    "is_point_in_cone",
]
