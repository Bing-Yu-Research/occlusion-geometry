"""
Quartic equation solver using companion matrix eigenvalue method.

Solves equations of the form:
    p4 * s^4 + p3 * s^3 + p2 * s^2 + p1 * s + p0 = 0

Uses the companion matrix approach for numerical stability.
"""
import numpy as np
from typing import Union, List


def companion_matrix_roots(coeffs: Union[np.ndarray, List[float]]) -> np.ndarray:
    """
    Find roots of a polynomial using the companion matrix method.
    
    For a polynomial:
        p_n * x^n + p_{n-1} * x^{n-1} + ... + p_1 * x + p_0 = 0
    
    The companion matrix is:
        [0  0  ...  0  -p_0/p_n]
        [1  0  ...  0  -p_1/p_n]
        [0  1  ...  0  -p_2/p_n]
        [...     ...      ...  ]
        [0  0  ...  1  -p_{n-1}/p_n]
    
    The eigenvalues of this matrix are the roots of the polynomial.
    
    Args:
        coeffs: Coefficients [p_n, p_{n-1}, ..., p_1, p_0] where p_n != 0
        
    Returns:
        Array of complex roots
        
    Raises:
        ValueError: If leading coefficient is zero
    """
    coeffs = np.asarray(coeffs, dtype=float)
    
    if coeffs.shape[0] < 2:
        raise ValueError("At least 2 coefficients required")
    
    # Normalize so leading coefficient is 1
    if abs(coeffs[0]) < 1e-15:
        raise ValueError(f"Leading coefficient cannot be zero: {coeffs[0]}")
    
    # Normalize coefficients
    coeffs_normalized = coeffs / coeffs[0]
    n = len(coeffs) - 1  # Degree of polynomial
    
    # Build companion matrix
    # Standard form: eigenvalues of companion matrix are roots of polynomial
    # For p_n*x^n + p_{n-1}*x^{n-1} + ... + p_1*x + p_0 = 0
    # The companion matrix has:
    # - First row: [0, 0, ..., 0, -p_0/p_n]
    # - Second row: [1, 0, ..., 0, -p_1/p_n]
    # - ...
    # - Last row: [0, 0, ..., 1, -p_{n-1}/p_n]
    
    companion = np.zeros((n, n), dtype=float)
    
    # Set subdiagonal to 1 (shifts for polynomial basis)
    if n > 1:
        companion[1:, :-1] = np.eye(n - 1)
    
    # Set last column to -coefficients (p_0 to p_{n-1}, normalized by p_n)
    # coeffs_normalized[1:] is [p_{n-1}/p_n, p_{n-2}/p_n, ..., p_1/p_n, p_0/p_n]
    # We need [-p_0/p_n, -p_1/p_n, ..., -p_{n-1}/p_n]
    # So reverse and negate
    companion[:, -1] = -coeffs_normalized[1:][::-1]
    
    # Compute eigenvalues
    roots = np.linalg.eigvals(companion)
    
    return roots


def solve_quartic(
    p4: float,
    p3: float,
    p2: float,
    p1: float,
    p0: float,
    real_only: bool = True,
    imag_tolerance: float = 1e-6
) -> np.ndarray:
    """
    Solve a quartic equation using the companion matrix method.
    
    Solves: p4 * s^4 + p3 * s^3 + p2 * s^2 + p1 * s + p0 = 0
    
    Args:
        p4: Coefficient of s^4 (must be non-zero)
        p3: Coefficient of s^3
        p2: Coefficient of s^2
        p1: Coefficient of s^1
        p0: Constant term
        real_only: If True, return only real roots
        imag_tolerance: Tolerance for considering a root as real
        
    Returns:
        Array of roots (real roots only if real_only=True)
    """
    coeffs = np.array([p4, p3, p2, p1, p0], dtype=float)
    
    # Compute all roots
    roots = companion_matrix_roots(coeffs)
    
    if real_only:
        # Filter to real roots only
        real_mask = np.abs(roots.imag) < imag_tolerance
        real_roots = roots[real_mask].real
        return real_roots
    
    return roots


def evaluate_polynomial(coeffs: Union[np.ndarray, List[float]], x: Union[float, np.ndarray, complex]) -> Union[float, np.ndarray, complex]:
    """
    Evaluate a polynomial at given points.
    
    Args:
        coeffs: Coefficients [p_n, p_{n-1}, ..., p_1, p_0]
        x: Point(s) at which to evaluate (can be complex)
        
    Returns:
        Polynomial value(s) at x
    """
    coeffs = np.asarray(coeffs, dtype=float)
    x = np.asarray(x)
    
    # Use Horner's method for numerical stability
    result = coeffs[0]
    for c in coeffs[1:]:
        result = result * x + c
    
    return result


def verify_roots(
    coeffs: Union[np.ndarray, List[float]],
    roots: np.ndarray,
    tolerance: float = 1e-10
) -> np.ndarray:
    """
    Verify roots by computing residuals.
    
    Args:
        coeffs: Polynomial coefficients
        roots: Roots to verify
        tolerance: Maximum acceptable residual
        
    Returns:
        Boolean array indicating which roots are valid
    """
    residuals = np.abs(evaluate_polynomial(coeffs, roots))
    return residuals < tolerance


def solve_quartic_robust(
    p4: float,
    p3: float,
    p2: float,
    p1: float,
    p0: float,
    residual_tolerance: float = 1e-10
) -> np.ndarray:
    """
    Solve quartic and verify all roots meet residual tolerance.
    
    Args:
        p4: Coefficient of s^4
        p3: Coefficient of s^3
        p2: Coefficient of s^2
        p1: Coefficient of s^1
        p0: Constant term
        residual_tolerance: Maximum acceptable residual for roots
        
    Returns:
        Array of verified real roots
        
    Raises:
        RuntimeError: If any root fails verification
    """
    coeffs = np.array([p4, p3, p2, p1, p0], dtype=float)
    roots = solve_quartic(p4, p3, p2, p1, p0, real_only=True)
    
    # Verify residuals
    residuals = np.abs(evaluate_polynomial(coeffs, roots))
    valid_mask = residuals < residual_tolerance
    
    if not np.all(valid_mask):
        bad_roots = roots[~valid_mask]
        bad_residuals = residuals[~valid_mask]
        raise RuntimeError(
            f"Some roots failed verification: roots={bad_roots}, residuals={bad_residuals}"
        )
    
    return roots
