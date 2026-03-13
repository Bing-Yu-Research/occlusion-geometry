"""
Polynomial utilities for occlusion-geometry library.
"""
import numpy as np
from typing import Union, List, Tuple


def construct_quartic_coefficients(
    K1: float,
    K2: float,
    K3: float,
    K4: float,
    K5: float
) -> Tuple[float, float, float, float, float]:
    """
    Construct quartic polynomial coefficients from K_i parameters.
    
    Based on the paper's derivation, the quartic equation is:
        p4 * s^4 + p3 * s^3 + p2 * s^2 + p1 * s + p0 = 0
    
    Where:
        p4 = K2 - K5
        p3 = 2*(K4 - K3)
        p2 = 4*K1 - 2*K2
        p1 = 2*(K4 + K3)
        p0 = K2 + K5
    
    Args:
        K1, K2, K3, K4, K5: Intermediate parameters from the derivation
        
    Returns:
        Tuple of (p4, p3, p2, p1, p0) coefficients
    """
    p4 = K2 - K5
    p3 = 2.0 * (K4 - K3)
    p2 = 4.0 * K1 - 2.0 * K2
    p1 = 2.0 * (K4 + K3)
    p0 = K2 + K5
    
    return p4, p3, p2, p1, p0


def evaluate_polynomial(coeffs: Union[np.ndarray, List[float]], x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Evaluate a polynomial at given points using Horner's method.
    
    For polynomial: p_n * x^n + p_{n-1} * x^{n-1} + ... + p_1 * x + p_0
    
    Args:
        coeffs: Coefficients [p_n, p_{n-1}, ..., p_1, p_0]
        x: Point(s) at which to evaluate
        
    Returns:
        Polynomial value(s) at x
    """
    coeffs = np.asarray(coeffs, dtype=float)
    x = np.asarray(x, dtype=float)
    
    # Horner's method
    result = coeffs[0]
    for c in coeffs[1:]:
        result = result * x + c
    
    return result


def compute_derivative(coeffs: Union[np.ndarray, List[float]]) -> np.ndarray:
    """
    Compute derivative of a polynomial.
    
    Args:
        coeffs: Coefficients [p_n, p_{n-1}, ..., p_1, p_0]
        
    Returns:
        Coefficients of the derivative
    """
    coeffs = np.asarray(coeffs, dtype=float)
    n = len(coeffs) - 1
    
    if n == 0:
        return np.array([0.0])
    
    # Derivative: n*p_n * x^{n-1} + (n-1)*p_{n-1} * x^{n-2} + ... + 1*p_1
    derivative_coeffs = np.array([coeffs[i] * (n - i) for i in range(n)])
    
    return derivative_coeffs


def find_critical_points(
    coeffs: Union[np.ndarray, List[float]],
    x_min: float,
    x_max: float
) -> np.ndarray:
    """
    Find critical points (where derivative is zero) within an interval.
    
    Args:
        coeffs: Polynomial coefficients
        x_min: Minimum x value
        x_max: Maximum x value
        
    Returns:
        Array of critical points in [x_min, x_max]
    """
    from .quartic_solver import companion_matrix_roots
    
    # Compute derivative
    deriv_coeffs = compute_derivative(coeffs)
    
    # Find roots of derivative
    critical_points = companion_matrix_roots(deriv_coeffs)
    
    # Filter to real points in interval
    real_mask = np.abs(critical_points.imag) < 1e-10
    real_points = critical_points[real_mask].real
    
    # Filter to interval
    interval_mask = (real_points >= x_min) & (real_points <= x_max)
    
    return real_points[interval_mask]


def polyval_from_roots(roots: np.ndarray, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Evaluate polynomial from its roots: (x - r1) * (x - r2) * ... * (x - rn)
    
    Args:
        roots: Roots of the polynomial
        x: Point(s) at which to evaluate
        
    Returns:
        Polynomial value(s) at x
    """
    roots = np.asarray(roots)
    x = np.asarray(x)
    
    result = np.ones_like(x, dtype=float)
    for r in roots:
        result = result * (x - r)
    
    return result


def wilkinson_polynomial(n: int) -> np.ndarray:
    """
    Generate Wilkinson polynomial coefficients for testing.
    
    The Wilkinson polynomial has roots at 1, 2, ..., n and is known
    to be ill-conditioned for root-finding.
    
    Args:
        n: Degree of polynomial
        
    Returns:
        Coefficients of the Wilkinson polynomial
    """
    # Start with (x - 1)
    coeffs = np.array([1.0, -1.0])
    
    for k in range(2, n + 1):
        # Multiply by (x - k)
        new_coeffs = np.convolve(coeffs, [1.0, -k])
        coeffs = new_coeffs
    
    return coeffs
