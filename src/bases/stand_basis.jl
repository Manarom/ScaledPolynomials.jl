



derivative_coefficients(p::StandPoly{N,T}) where {N,T} = ntuple(i -> i * p.coeffs[i + 1], N - 1)
eval_scaled_monomial(::StandPoly, degree::Int, x, a, b) = x^degree
eval_monomial(p::StandPoly, degree::Int, x) =
    eval_scaled_monomial(p, degree, x, left_scaler(p), right_scaler(p))
"""
    Function to evaluate polynomials
"""
(p::StandPoly)(x::Number) = eval_poly(p, x)
eval_scaled_poly(p::StandPoly,x,_,_) = evalpoly(x, p.coeffs)
eval_poly(p::StandPoly, x) = evalpoly(x, p.coeffs)