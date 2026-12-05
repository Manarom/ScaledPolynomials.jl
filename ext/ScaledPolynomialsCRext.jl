module ScaledPolynomialsCRext

using ScaledPolynomials
using ChainRulesCore

const SP = ScaledPolynomials

function _coeff_tangent(p::SP.AbstractPoly, x)
    n = SP.parnumber(p)
    b = ntuple(i -> _basis_value(p, i - 1, x), n)
    return b
end

_basis_value(p::SP.StandPoly, i::Int, x) = x^i

function _basis_value(p::SP.ChebPoly, i::Int, x)
    i == 0 && return one(typeof(x))
    i == 1 && return x
    tm2 = one(typeof(x))
    tm1 = x
    @inbounds for k in 2:i
        tm = 2x * tm1 - tm2
        tm2, tm1 = tm1, tm
    end
    return tm1
end

function _basis_value(p::SP.LegPoly, i::Int, x)
    i == 0 && return one(typeof(x))
    i == 1 && return x
    pm2 = one(typeof(x))
    pm1 = x
    @inbounds for k in 2:i
        pm = ((2k - 1) * x * pm1 - (k - 1) * pm2) / k
        pm2, pm1 = pm1, pm
    end
    return pm1
end

_basis_value(p::Union{SP.BernsteinSymPoly,SP.BernsteinPoly}, i::Int, x) =
    SP.eval_monomial(p, i, x)

_basis_value(p::SP.TrigPoly, i::Int, x) =
    SP.eval_monomial(p, i, x)

function _poly_tangent(p::SP.AbstractPoly, coeff_tangent)
    return Tangent{typeof(p)}(; coeffs=coeff_tangent)
end

function _tangent_field(tangent, field::Symbol, fallback)
    tangent isa NoTangent && return fallback
    hasproperty(tangent, field) || return fallback
    value = getproperty(tangent, field)
    value isa ZeroTangent && return fallback
    return value
end

_zero_tangent_if_nothing(value) = value === nothing ? NoTangent() : value

function ChainRulesCore.frule((Δself, Δx), p::SP.AbstractPoly, x)
    y = p(x)
    basis = _coeff_tangent(p, x)

    Δcoeffs = _tangent_field(Δself, :coeffs, NoTangent())
    dy = Δx isa NoTangent ? zero(y) : Δx * SP.derivative(p)(x)

    if Δcoeffs isa NoTangent || Δcoeffs isa ZeroTangent
        return y, dy
    end

    n = length(basis)
    coeff_sum = zero(y)
    @inbounds for i in 1:n
        coeff_sum += Δcoeffs[i] * basis[i]
    end
    return y, dy + coeff_sum
end

function ChainRulesCore.rrule(p::SP.AbstractPoly, x)
    y = p(x)

    function pullback(dy)
        dy = _zero_tangent_if_nothing(dy)
        dy isa NoTangent && return (NoTangent(), NoTangent())
        dy isa ZeroTangent && return (Tangent{typeof(p)}(; coeffs=ZeroTangent()), ZeroTangent())

        dx = dy * SP.derivative(p)(x)
        basis = _coeff_tangent(p, x)
        dp_coeffs = map(v -> dy * v, basis)
        dp = _poly_tangent(p, dp_coeffs)
        return (dp, dx)
    end

    return y, pullback
end

function ChainRulesCore.frule((Δsp, Δx), sp::SP.ScaledPolynomial, x)
    y = sp(x)

    xmin = sp.xmin
    xmax = sp.xmax
    span = xmax - xmin
    scale = SP.scale_span() / span
    ξ = SP.scale_x_to_ξ(x, sp)

    dy_dx = Δx isa NoTangent ? zero(y) : SP.derivative(sp)(x) * Δx

    Δpoly = _tangent_field(Δsp, :poly, NoTangent())
    Δcoeffs = Δpoly isa NoTangent ? NoTangent() : _tangent_field(Δpoly, :coeffs, NoTangent())

    coeff_sum = zero(y)
    if !(Δcoeffs isa NoTangent || Δcoeffs isa ZeroTangent)
        basis = _coeff_tangent(sp.poly, ξ)
        @inbounds for i in eachindex(basis)
            coeff_sum += Δcoeffs[i] * basis[i]
        end
    end

    Δxmin = _tangent_field(Δsp, :xmin, NoTangent())
    Δxmax = _tangent_field(Δsp, :xmax, NoTangent())
    dy_bound = zero(y)
    dξ_dxmin = SP.scale_span() * (x - xmax) / (span^2)
    dξ_dxmax = SP.scale_span() * (xmin - x) / (span^2)
    dy_dξ = SP.derivative(sp.poly)(ξ)

    if !(Δxmin isa NoTangent || Δxmin isa ZeroTangent)
        dy_bound += dy_dξ * dξ_dxmin * Δxmin
    end
    if !(Δxmax isa NoTangent || Δxmax isa ZeroTangent)
        dy_bound += dy_dξ * dξ_dxmax * Δxmax
    end

    return y, dy_dx + coeff_sum + dy_bound
end

function ChainRulesCore.rrule(sp::SP.ScaledPolynomial, x)
    y = sp(x)

    function pullback(dy)
        dy isa NoTangent && return (NoTangent(), NoTangent())
        dy isa ZeroTangent && return (Tangent{typeof(sp)}(; poly=ZeroTangent(), xmin=ZeroTangent(), xmax=ZeroTangent()), ZeroTangent())

        xmin = sp.xmin
        xmax = sp.xmax
        span = xmax - xmin
        ξ = SP.scale_x_to_ξ(x, sp)

        dx_dy = dy * (SP.scale_span() / span) * SP.derivative(sp.poly)(ξ)

        basis = _coeff_tangent(sp.poly, ξ)
        dp_coeffs = map(v -> dy * v, basis)
        dp = Tangent{typeof(sp.poly)}(; coeffs=dp_coeffs)

        dξ_dxmin = SP.scale_span() * (x - xmax) / (span^2)
        dξ_dxmax = SP.scale_span() * (xmin - x) / (span^2)
        dy_dξ = SP.derivative(sp.poly)(ξ)

        dxmin = dy * dy_dξ * dξ_dxmin
        dxmax = dy * dy_dξ * dξ_dxmax
        dsp = Tangent{typeof(sp)}(; poly=dp, xmin=dxmin, xmax=dxmax)

        return (dsp, dx_dy)
    end

    return y, pullback
end

end
