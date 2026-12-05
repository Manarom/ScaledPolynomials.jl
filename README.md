# ScaledPolynomials

[![Build Status](https://github.com/Manarom/ScaledPolynomials.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Manarom/ScaledPolynomials.jl/actions/workflows/CI.yml?query=branch%3Amain)

# ScaledPolynomials.jl

This is a small utility package for working with polynomials (Chebyshev, Legendre, Bernstein, etc.) on arbitrary intervals $[x_{min}, x_{max}]$.

The main goal is to eliminate manual coordinate mapping between your working range and the standard interval (e.g., $[-1, 1]$).

### Features:
* **Automatic Mapping**: The `ScaledPolynomial` wrapper handles $x \to \xi$ transformation during evaluation.
* **Minimal Dependencies**: Built only on `LinearAlgebra` and `StaticArrays`. No heavy external packages.
* **Performance**: Leverages `StaticArrays` for coefficients and the Clenshaw scheme for stable evaluation
(check tests for performance comparison).
* **Bases**: Supports Chebyshev (`ChebPoly`), Legendre (`LegPoly`), Bernstein, Standard, and Trigonometric polynomials.
* **Utilities**: Quick derivative computation and basic `polyfit` via Vandermonde matrices.
* **autodiff**: Autodifferenctiation support thtough type promotion and  `ChainFulesCore`

### Installation

Since this package is not registered in the General registry, you can install it directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/Manarom/ScaledPolynomials.jl.git")
```

### B-splines with BSplineKit

`BSplineKit` is an optional dependency. Load it alongside `ScaledPolynomials` to activate the `BSplinePoly` integration.

```julia
using ScaledPolynomials, BSplineKit

basis = BSplineBasis(BSplineOrder(4), range(0.0, 10.0; length=8))
coefficients = zeros(length(basis))
p = BSplinePoly(basis, coefficients)

value = p(4.5)
gradient = coefficient_gradient(p, 4.5)
dp_dT = ScaledPolynomials.derivative(p)(4.5)
```

### Quick Start

```julia
using ScaledPolynomials, StaticArrays

# Create a Bernstein basis polynomial on a custom interval 0.0 - 10.0

p = ScaledPolynomial(BernsteinSymPoly, (1.0, 0.5, 0.1), 0.0, 10.0)

# Evaluate at a specific point
val = p(5.0) 

# Compute the derivative (returns a new ScaledPolynomial)
dp = derivative(p) 
```