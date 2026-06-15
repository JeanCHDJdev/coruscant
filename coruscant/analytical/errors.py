# -*- coding: utf-8 -*-
"""
Analytical error propagation framework.

Implements first-order (linear) error propagation:
    δz² = Σᵢ (∂f/∂xᵢ)² δxᵢ²  [uncorrelated]
    δz² = Σᵢⱼ (∂f/∂xᵢ)(∂f/∂xⱼ) Cᵢⱼ  [correlated, Cᵢⱼ = ρᵢⱼ δxᵢ δxⱼ]

All arithmetic operators on Measurement objects use exact analytical partial derivatives.
The generic propagate() function uses numerical finite differences when analytical
partials are not supplied.
"""

from __future__ import annotations

import numpy as np

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

ArrayLike = Union[float, np.ndarray]


class ErrorPropagationError(Exception):
    """Raised when error propagation is analytically ill-defined."""


@dataclass
class Measurement:
    """
    A scalar or array measurement with associated 1-sigma uncertainty.

    Parameters
    ----------
    value : float or ndarray
        Central value(s).
    error : float or ndarray
        1-sigma uncertainty (must be non-negative, finite, same shape as value).

    Examples
    --------
    >>> x = Measurement(3.0, 0.1)
    >>> y = Measurement(4.0, 0.2)
    >>> z = x + y          # Measurement(7.0 ± 0.2236)
    >>> z = x * y          # Measurement(12.0 ± 0.7211)
    >>> z = propagate(np.sin, x)
    """

    value: ArrayLike
    error: ArrayLike

    def __post_init__(self) -> None:
        self.value = np.asarray(self.value, dtype=float)
        self.error = np.asarray(self.error, dtype=float)

        if self.value.shape != self.error.shape:
            raise ValueError(
                f"value and error must have the same shape, "
                f"got {self.value.shape} and {self.error.shape}"
            )
        if np.any(self.error < 0):
            bad = self.error[self.error < 0]
            raise ValueError(
                f"error must be non-negative everywhere; found negative values: {bad}"
            )
        if np.any(~np.isfinite(self.error)):
            raise ValueError("error contains NaN or Inf values")
        if np.any(~np.isfinite(self.value)):
            raise ValueError("value contains NaN or Inf values")

    # ------------------------------------------------------------------ #
    # Arithmetic: exact analytical partial derivatives                     #
    # ------------------------------------------------------------------ #

    def __neg__(self) -> Measurement:
        # z = -x  =>  δz = δx
        return Measurement(-self.value, self.error.copy())

    def __add__(self, other: Union[Measurement, ArrayLike]) -> Measurement:
        # z = x + y  =>  δz = sqrt(δx² + δy²)
        if isinstance(other, Measurement):
            return Measurement(
                self.value + other.value,
                np.sqrt(self.error**2 + other.error**2),
            )
        other = np.asarray(other, dtype=float)
        return Measurement(self.value + other, self.error.copy())

    def __radd__(self, other: Union[Measurement, ArrayLike]) -> Measurement:
        return self.__add__(other)

    def __sub__(self, other: Union[Measurement, ArrayLike]) -> Measurement:
        # z = x - y  =>  δz = sqrt(δx² + δy²)
        if isinstance(other, Measurement):
            return Measurement(
                self.value - other.value,
                np.sqrt(self.error**2 + other.error**2),
            )
        other = np.asarray(other, dtype=float)
        return Measurement(self.value - other, self.error.copy())

    def __rsub__(self, other: Union[Measurement, ArrayLike]) -> Measurement:
        other = np.asarray(other, dtype=float)
        return Measurement(other - self.value, self.error.copy())

    def __mul__(self, other: Union[Measurement, ArrayLike]) -> Measurement:
        # z = x*y  =>  δz = sqrt((y·δx)² + (x·δy)²)
        # Direct form avoids division by zero at x=0 or y=0.
        if isinstance(other, Measurement):
            val = self.value * other.value
            err = np.sqrt((other.value * self.error) ** 2 + (self.value * other.error) ** 2)
            return Measurement(val, err)
        other = np.asarray(other, dtype=float)
        return Measurement(self.value * other, np.abs(other) * self.error)

    def __rmul__(self, other: Union[Measurement, ArrayLike]) -> Measurement:
        return self.__mul__(other)

    def __truediv__(self, other: Union[Measurement, ArrayLike]) -> Measurement:
        # z = x/y  =>  ∂z/∂x = 1/y,  ∂z/∂y = -x/y²
        # δz = sqrt((δx/y)² + (x·δy/y²)²)
        if isinstance(other, Measurement):
            if np.any(other.value == 0):
                raise ErrorPropagationError(
                    "Division by a Measurement whose value is zero is undefined."
                )
            val = self.value / other.value
            err = np.sqrt(
                (self.error / other.value) ** 2
                + (self.value * other.error / other.value**2) ** 2
            )
            return Measurement(val, err)
        other = np.asarray(other, dtype=float)
        if np.any(other == 0):
            raise ErrorPropagationError("Division by zero.")
        return Measurement(self.value / other, self.error / np.abs(other))

    def __rtruediv__(self, other: ArrayLike) -> Measurement:
        # z = c/x  =>  ∂z/∂x = -c/x²  =>  δz = |c/x²| · δx = |z/x| · δx
        other = np.asarray(other, dtype=float)
        if np.any(self.value == 0):
            raise ErrorPropagationError(
                "Division by a Measurement whose value is zero is undefined."
            )
        val = other / self.value
        err = np.abs(other / self.value**2) * self.error
        return Measurement(val, err)

    def __pow__(self, n: Union[float, int]) -> Measurement:
        # z = x^n  =>  δz = |n| · |x|^(n-1) · δx
        val = self.value**n
        err = np.abs(n) * np.abs(self.value) ** (n - 1) * self.error
        return Measurement(val, err)

    def __abs__(self) -> Measurement:
        # z = |x|  =>  δz = δx  (derivative is ±1 almost everywhere; undefined at 0)
        if np.any(self.value == 0):
            raise ErrorPropagationError(
                "|x| is not differentiable at x=0; error propagation is undefined."
            )
        return Measurement(np.abs(self.value), self.error.copy())

    # ------------------------------------------------------------------ #
    # Transcendental functions (as methods)                               #
    # ------------------------------------------------------------------ #

    def log(self) -> Measurement:
        """Natural logarithm.  z = ln(x)  =>  δz = δx / |x|"""
        if np.any(self.value <= 0):
            raise ErrorPropagationError(
                f"log requires strictly positive values; got min={self.value.min()}"
            )
        return Measurement(np.log(self.value), self.error / np.abs(self.value))

    def log10(self) -> Measurement:
        """Base-10 logarithm.  z = log10(x)  =>  δz = δx / (|x| · ln 10)"""
        if np.any(self.value <= 0):
            raise ErrorPropagationError(
                f"log10 requires strictly positive values; got min={self.value.min()}"
            )
        return Measurement(np.log10(self.value), self.error / (np.abs(self.value) * np.log(10)))

    def log2(self) -> Measurement:
        """Base-2 logarithm.  z = log2(x)  =>  δz = δx / (|x| · ln 2)"""
        if np.any(self.value <= 0):
            raise ErrorPropagationError(
                f"log2 requires strictly positive values; got min={self.value.min()}"
            )
        return Measurement(np.log2(self.value), self.error / (np.abs(self.value) * np.log(2)))

    def exp(self) -> Measurement:
        """Exponential.  z = e^x  =>  δz = |e^x| · δx"""
        val = np.exp(self.value)
        return Measurement(val, np.abs(val) * self.error)

    def sqrt(self) -> Measurement:
        """Square root.  z = sqrt(x)  =>  δz = δx / (2·sqrt(x))"""
        if np.any(self.value < 0):
            raise ErrorPropagationError(
                f"sqrt requires non-negative values; got min={self.value.min()}"
            )
        val = np.sqrt(self.value)
        # Avoid division by zero at x=0: derivative is infinite there
        if np.any(self.value == 0):
            raise ErrorPropagationError(
                "sqrt is not differentiable at x=0; error propagation is undefined."
            )
        return Measurement(val, self.error / (2 * val))

    def sin(self) -> Measurement:
        """Sine.  z = sin(x)  =>  δz = |cos(x)| · δx"""
        return Measurement(np.sin(self.value), np.abs(np.cos(self.value)) * self.error)

    def cos(self) -> Measurement:
        """Cosine.  z = cos(x)  =>  δz = |sin(x)| · δx"""
        return Measurement(np.cos(self.value), np.abs(np.sin(self.value)) * self.error)

    def tan(self) -> Measurement:
        """Tangent.  z = tan(x)  =>  δz = δx / cos²(x)"""
        cos2 = np.cos(self.value) ** 2
        if np.any(np.isclose(cos2, 0)):
            raise ErrorPropagationError(
                "tan is undefined (or divergent) at x = π/2 + nπ."
            )
        return Measurement(np.tan(self.value), self.error / cos2)

    def arcsin(self) -> Measurement:
        """Arcsine.  z = arcsin(x)  =>  δz = δx / sqrt(1 - x²)"""
        if np.any(np.abs(self.value) >= 1):
            raise ErrorPropagationError(
                "arcsin requires |x| < 1; derivative diverges at ±1."
            )
        return Measurement(np.arcsin(self.value), self.error / np.sqrt(1 - self.value**2))

    def arccos(self) -> Measurement:
        """Arccosine.  z = arccos(x)  =>  δz = δx / sqrt(1 - x²)"""
        if np.any(np.abs(self.value) >= 1):
            raise ErrorPropagationError(
                "arccos requires |x| < 1; derivative diverges at ±1."
            )
        return Measurement(np.arccos(self.value), self.error / np.sqrt(1 - self.value**2))

    def arctan(self) -> Measurement:
        """Arctangent.  z = arctan(x)  =>  δz = δx / (1 + x²)"""
        return Measurement(np.arctan(self.value), self.error / (1 + self.value**2))

    def sinh(self) -> Measurement:
        """Hyperbolic sine.  z = sinh(x)  =>  δz = |cosh(x)| · δx"""
        return Measurement(np.sinh(self.value), np.abs(np.cosh(self.value)) * self.error)

    def cosh(self) -> Measurement:
        """Hyperbolic cosine.  z = cosh(x)  =>  δz = |sinh(x)| · δx"""
        return Measurement(np.cosh(self.value), np.abs(np.sinh(self.value)) * self.error)

    def tanh(self) -> Measurement:
        """Hyperbolic tangent.  z = tanh(x)  =>  δz = δx / cosh²(x)"""
        return Measurement(np.tanh(self.value), self.error / np.cosh(self.value) ** 2)

    # ------------------------------------------------------------------ #
    # Convenience properties                                              #
    # ------------------------------------------------------------------ #

    @property
    def relative_error(self) -> np.ndarray:
        """δx / |x|.  Raises if any value is zero."""
        if np.any(self.value == 0):
            raise ErrorPropagationError(
                "relative_error is undefined where value == 0."
            )
        return self.error / np.abs(self.value)

    @property
    def snr(self) -> np.ndarray:
        """Signal-to-noise ratio: |value| / error."""
        if np.any(self.error == 0):
            raise ErrorPropagationError("snr is undefined where error == 0.")
        return np.abs(self.value) / self.error

    @property
    def variance(self) -> np.ndarray:
        return self.error**2

    def __repr__(self) -> str:
        v = float(self.value) if self.value.ndim == 0 else self.value
        e = float(self.error) if self.error.ndim == 0 else self.error
        return f"Measurement({v} ± {e})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Measurement):
            return NotImplemented
        return bool(np.array_equal(self.value, other.value) and np.array_equal(self.error, other.error))


# ------------------------------------------------------------------ #
# Module-level wrappers (numpy-like API)                              #
# ------------------------------------------------------------------ #


def log(m: Measurement) -> Measurement:
    """Natural logarithm of a Measurement."""
    return m.log()


def log10(m: Measurement) -> Measurement:
    return m.log10()


def log2(m: Measurement) -> Measurement:
    return m.log2()


def exp(m: Measurement) -> Measurement:
    return m.exp()


def sqrt(m: Measurement) -> Measurement:
    return m.sqrt()


def sin(m: Measurement) -> Measurement:
    return m.sin()


def cos(m: Measurement) -> Measurement:
    return m.cos()


def tan(m: Measurement) -> Measurement:
    return m.tan()


def arcsin(m: Measurement) -> Measurement:
    return m.arcsin()


def arccos(m: Measurement) -> Measurement:
    return m.arccos()


def arctan(m: Measurement) -> Measurement:
    return m.arctan()


def sinh(m: Measurement) -> Measurement:
    return m.sinh()


def cosh(m: Measurement) -> Measurement:
    return m.cosh()


def tanh(m: Measurement) -> Measurement:
    return m.tanh()


# ------------------------------------------------------------------ #
# Generic propagation                                                  #
# ------------------------------------------------------------------ #


def _numerical_jacobian(
    func: Callable,
    values: list[np.ndarray],
    step_size: float,
) -> list[np.ndarray]:
    """Centered finite-difference Jacobian of func w.r.t. each input."""
    grads = []
    for i, vi in enumerate(values):
        h = step_size * (1.0 + np.abs(vi))
        vals_p = [v.copy() if isinstance(v, np.ndarray) else v for v in values]
        vals_m = [v.copy() if isinstance(v, np.ndarray) else v for v in values]
        vals_p[i] = vi + h
        vals_m[i] = vi - h
        grad = (func(*vals_p) - func(*vals_m)) / (2.0 * h)
        grads.append(grad)
    return grads


def _validate_correlation(corr: np.ndarray, n: int) -> None:
    if corr.shape != (n, n):
        raise ValueError(f"correlation matrix must be shape ({n}, {n}), got {corr.shape}")
    if not np.allclose(corr, corr.T, atol=1e-10):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-10):
        raise ValueError("correlation matrix diagonal entries must all be 1.0")
    if np.any(np.abs(corr) > 1.0 + 1e-10):
        bad = corr[np.abs(corr) > 1.0 + 1e-10]
        raise ValueError(
            f"correlation coefficients must lie in [-1, 1]; found: {bad}"
        )


def propagate(
    func: Callable,
    *measurements: Measurement,
    partials: Optional[Sequence[Callable]] = None,
    correlation: Optional[np.ndarray] = None,
    step_size: float = 1e-6,
) -> Measurement:
    """
    Propagate errors through an arbitrary function using first-order uncertainty propagation.

    For z = f(x₁, x₂, ..., xₙ):

        δz² = Σᵢ (∂f/∂xᵢ)² δxᵢ²                          [uncorrelated]
        δz² = Σᵢⱼ (∂f/∂xᵢ)(∂f/∂xⱼ) ρᵢⱼ δxᵢ δxⱼ            [correlated]

    Parameters
    ----------
    func : callable
        Function z = f(*values).  Must accept and return numpy-compatible arrays.
    *measurements : Measurement
        Input measurements (x₁, x₂, ...).
    partials : sequence of callables, optional
        Analytical partial derivatives [∂f/∂x₁, ∂f/∂x₂, ...], each with the
        same signature as func.  When provided, propagation is fully analytical.
        When omitted, the Jacobian is estimated via centered finite differences.
    correlation : ndarray of shape (n, n), optional
        Correlation matrix ρᵢⱼ between measurements.  Must be symmetric with
        unit diagonal and all entries in [-1, 1].  Defaults to identity (no
        correlation).
    step_size : float
        Relative step size for finite-difference Jacobian.  Ignored when
        partials are supplied.

    Returns
    -------
    Measurement
        Result with propagated uncertainty.

    Raises
    ------
    ErrorPropagationError
        If partials length mismatches n, or if the correlation matrix is invalid.
    ValueError
        If measurements have incompatible shapes.

    Examples
    --------
    >>> x = Measurement(1.0, 0.1)
    >>> y = Measurement(2.0, 0.2)

    # Analytical: provide partials explicitly
    >>> z = propagate(lambda x, y: np.sin(x) * y,
    ...               x, y,
    ...               partials=[lambda x, y: np.cos(x) * y,   # ∂/∂x
    ...                         lambda x, y: np.sin(x)])       # ∂/∂y

    # Numerical Jacobian (automatic)
    >>> z = propagate(lambda x, y: np.sin(x) * y, x, y)

    # With correlation ρ(x,y) = 0.5
    >>> import numpy as np
    >>> corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    >>> z = propagate(lambda x, y: x + y, x, y, correlation=corr)
    """
    if len(measurements) == 0:
        raise ErrorPropagationError("At least one Measurement must be provided.")

    n = len(measurements)
    values = [m.value for m in measurements]
    errors = [m.error for m in measurements]

    result_value = func(*values)

    # Compute gradients
    if partials is not None:
        if len(partials) != n:
            raise ErrorPropagationError(
                f"Expected {n} partial derivative functions (one per Measurement), "
                f"got {len(partials)}."
            )
        grads = [p(*values) for p in partials]
    else:
        grads = _numerical_jacobian(func, values, step_size)

    # Propagate variance
    if correlation is None:
        # Uncorrelated: δz² = Σᵢ (∂f/∂xᵢ)² δxᵢ²
        variance = sum(g**2 * e**2 for g, e in zip(grads, errors))
    else:
        corr = np.asarray(correlation, dtype=float)
        _validate_correlation(corr, n)

        # Build g_e[i] = grad_i * error_i  (shape: scalar or (N,))
        # variance = Σᵢⱼ g_e[i] * ρᵢⱼ * g_e[j]
        #
        # Scalar case:  variance = g_e @ corr @ g_e   (standard quadratic form)
        # Array case:   variance[k] = einsum('i,ij,j->',  g_e[:,k], corr, g_e[:,k])
        #                           = einsum('ik,ij,jk->k', g_e, corr, g_e)

        ge_list = [g * e for g, e in zip(grads, errors)]
        ge = np.array(ge_list)  # (n,) for scalars or (n, N) for arrays

        if ge.ndim == 1:
            variance = float(ge @ corr @ ge)
        else:
            variance = np.einsum("ik,ij,jk->k", ge, corr, ge)

    # Guard against tiny negative variance from floating-point cancellation
    variance = np.maximum(variance, 0.0)

    return Measurement(result_value, np.sqrt(variance))
