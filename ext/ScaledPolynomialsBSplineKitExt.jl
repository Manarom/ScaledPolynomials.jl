module ScaledPolynomialsBSplineKitExt

using ScaledPolynomials
using BSplineKit
using LinearAlgebra: qr
using StaticArrays: SMatrix, SVector, StaticVector

const SP = ScaledPolynomials

function SP.basis_values(p::SP.BSplinePoly, x)
    value_type = promote_type(eltype(p.coeffs), typeof(x))
    last_index, values = BSplineKit.evaluate_all(
        p.basis, x, BSplineKit.Derivative(0), value_type)
    first_index = last_index - length(values) + 1
    return (indices=first_index:last_index, values=reverse(values))
end

(p::SP.BSplinePoly)(x) = SP.eval_with_coeffs(p, p.coeffs, x)
SP.eval_poly(p::SP.BSplinePoly, x) = p(x)

function SP.derivative(p::SP.BSplinePoly)
    spline = BSplineKit.Spline(p.basis, p.coeffs)
    derivative_spline = BSplineKit.Derivative(1) * spline
    return SP.BSplinePoly(
        BSplineKit.basis(derivative_spline),
        BSplineKit.coefficients(derivative_spline),
    )
end

SP.left_scaler(p::SP.BSplinePoly) = first(BSplineKit.boundaries(p.basis))
SP.right_scaler(p::SP.BSplinePoly) = last(BSplineKit.boundaries(p.basis))
SP.scalers(p::SP.BSplinePoly) = BSplineKit.boundaries(p.basis)
SP.scale_span(p::SP.BSplinePoly) = SP.right_scaler(p) - SP.left_scaler(p)
SP.poly_name(::SP.BSplinePoly) = :bspline
SP.poly_name(::Type{<:SP.BSplinePoly}) = :bspline

function SP.vander(p::SP.BSplinePoly, x::AbstractVector)
    value_type = promote_type(eltype(p.coeffs), eltype(x))
    matrix = Matrix{value_type}(undef, length(x), length(p.coeffs))
    return SP._fill_vander!(matrix, p, x)
end

"""
    VanderMatrix(x, p::BSplinePoly)

Construct a statically sized B-spline Vandermonde matrix for `x`, which must
be a `StaticVector` or tuple. Points must be sorted, lie inside the basis
domain, and be at least as numerous as the coefficients. Use `vander(p, x)`
for dynamically sized point vectors.
"""
function SP.VanderMatrix(
        x::Union{StaticVector{N,T},NTuple{N,T}}, p::SP.BSplinePoly,
    ) where {N,T}
    coefficient_count = length(p.coeffs)
    N >= coefficient_count || throw(ArgumentError(
        "VanderMatrix needs at least as many points as B-spline coefficients"))
    x_vector = SVector{N,T}(x)
    issorted(x_vector) || throw(ArgumentError("VanderMatrix points must be sorted"))
    SP.is_in_domain(p, x_vector) || throw(ArgumentError(
        "all Vandermonde points must lie within the B-spline basis domain"))

    value_type = promote_type(T, eltype(p.coeffs))
    matrix_type = SMatrix{N,coefficient_count,value_type,N * coefficient_count}
    vandermonde = matrix_type(SP.vander(p, x_vector))
    Q, R = qr(vandermonde)
    r_matrix_type = SMatrix{coefficient_count,coefficient_count,value_type,coefficient_count^2}
    xi, x_first, x_last = SP.scale_x_to_ξ(x_vector)
    normalized_x = SVector{N,value_type}(xi)

    return SP.VanderMatrix{N,coefficient_count,value_type,N * coefficient_count,
                           coefficient_count^2,typeof(p)}(
        vandermonde,
        vandermonde,
        matrix_type(Q),
        r_matrix_type(R),
        convert(value_type, x_first),
        convert(value_type, x_last),
        normalized_x,
    )
end

function SP.is_the_same_x(
        vandermatrix::SP.VanderMatrix{N,CN,T,NxCN,CNxCN,P},
        x::AbstractVector{T},
    ) where {N,CN,T<:AbstractFloat,NxCN,CNxCN,P<:SP.BSplinePoly}
    (length(x) == N && issorted(x)) || return false
    first(x) == vandermatrix.x_first || return false
    last(x) == vandermatrix.x_last || return false
    tolerance = 16 * eps(T)
    @inbounds for i in 1:N
        reconstructed_x = SP.scale_ξ_to_x(vandermatrix.xi[i], first(x), last(x))
        isapprox(x[i], reconstructed_x; atol=tolerance, rtol=tolerance) || return false
    end
    return true
end

"""
    polyfit!(p::BSplinePoly, x, y)

Fit the B-spline coefficients in place by least squares. The lengths of `x`
and `y` must match, and all fitting points must lie inside the basis domain.
"""
function SP.polyfit!(p::SP.BSplinePoly, x::AbstractVector, y::AbstractVector)
    length(x) == length(y) || throw(DimensionMismatch("x and y must have equal lengths"))
    SP.is_in_domain(p, x) || throw(ArgumentError(
        "all fitting points must lie within the B-spline basis domain"))
    fitted_coefficients = SP.vander(p, x) \ y
    copyto!(p.coeffs, fitted_coefficients)
    return p
end

"""
    polyfit(p::BSplinePoly, x, y)

Fit a B-spline by least squares and return a new `BSplinePoly`, leaving `p`
and its coefficients unchanged.
"""
function SP.polyfit(p::SP.BSplinePoly, x::AbstractVector, y::AbstractVector)
    length(x) == length(y) || throw(DimensionMismatch("x and y must have equal lengths"))
    SP.is_in_domain(p, x) || throw(ArgumentError(
        "all fitting points must lie within the B-spline basis domain"))
    fitted_coefficients = SP.vander(p, x) \ y
    return SP.BSplinePoly(p.basis, fitted_coefficients)
end

SP.is_in_domain(p::SP.BSplinePoly, x::Number) =
    SP.left_scaler(p) <= x <= SP.right_scaler(p)

SP.is_in_domain(p::SP.BSplinePoly, x) =
    SP.left_scaler(p) <= minimum(x) && maximum(x) <= SP.right_scaler(p)

end