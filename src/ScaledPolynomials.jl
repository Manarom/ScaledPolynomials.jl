module ScaledPolynomials
    using LinearAlgebra,  StaticArrays, RecipesBase

    import Base.Broadcast: broadcastable

    export BernsteinSymPoly, StandPoly , LegPoly , ChebPoly , ScaledPolynomial , AbstractPoly , VanderMatrix
    export BSplinePoly, basis_values

    export polyfit!, polyfit, polyfit_unscaled!, polyfit_unscaled, vander
    export eval_with_coeffs
    export coefficient_gradient
    
    
    const LEFT_SCALER = -1.0
    const RIGHT_SCALER = 1.0
    scalers() = (LEFT_SCALER, RIGHT_SCALER)
    scale_span() = RIGHT_SCALER - LEFT_SCALER
    left_scaler() = LEFT_SCALER
    right_scaler() = RIGHT_SCALER

    
    abstract type AbstractPoly{P,V,T} end

    """
        BSplinePoly(basis, coefficients)

    Store a B-spline basis and its full coefficient vector. Construct `basis`
    with BSplineKit and load the `BSplineKit` package to activate evaluation,
    derivative, and Vandermonde methods for this type.
    """
    struct BSplinePoly{B , C<:AbstractVector}
        basis::B
        coeffs::C
        function BSplinePoly(basis::B, coefficients::C) where {B,C<:AbstractVector}
            length(basis) == length(coefficients) || throw(DimensionMismatch(
                "basis has $(length(basis)) functions, but received $(length(coefficients)) coefficients"))
            new{B,C}(basis, coefficients)
        end
    end

    coeffs(p::BSplinePoly) = p.coeffs
    parnumber(p::BSplinePoly) = length(p.coeffs)
    Base.copy(p::BSplinePoly) = BSplinePoly(p.basis, copy(p.coeffs))
    broadcastable(p::BSplinePoly) = Ref(p)
    """
    derivative_coefficients(::T) where T <: AbstractPoly

returns NTuple of polynomial derivatives coefficients 
"""
derivative_coefficients(::T) where T <: AbstractPoly = throw(error("not implemented on $(T)"))

"""
    derivative_coefficients!(::AbstractVector{T}, ::P) where {T, P <: AbstractPoly{N,T}} where {N}

Fills in-place the vector polynomial coefficients derivative 

"""
function derivative_coefficients!(a::AbstractVector{T}, poly::P) where {T, P <: AbstractPoly{N,T}} where {N}
    copyto!(a , derivative_coefficients(poly))
end

"""
    derivative!(p1::AbstractPoly,p2::AbstractPoly)

Fills p1 coefficients from p2 derivative in-place
"""
function derivative!(p1::AbstractPoly,p2::AbstractPoly) 
    check_derivative_size_consistency(p1,p2)
    derivative_coefficients!(p1.coeffs, p2)
end
coeffs(p::AbstractPoly) = getfield(p,:coeffs)

scalers(::AbstractPoly) =  scalers()
scale_span(::AbstractPoly) = scale_span() 
left_scaler(::AbstractPoly) = left_scaler()
right_scaler(::AbstractPoly) = right_scaler()

broadcastable(x::AbstractPoly) = Ref(x)
    """
    check_derivative_size_consistency(::P, ::Q) where {P <: AbstractPoly{N,V1,R1}, Q <: AbstractPoly{M,V2,R2}} where {N, M,V1,V2,R1,R2}

Checks type and size consistency of the first argument to be filled from the second rgument derivative
"""
function check_derivative_size_consistency(::P, ::Q) where {P <: AbstractPoly{N,V1,R1}, Q <: AbstractPoly{M,V2,R2}} where {N, M,V1,V2,R1,R2} 
        @assert R1 == R2 "Polynomials must be of the same type"
        @assert N == M - 1 "Inconsistent size of coefficients vector, first argument polynomial should have N - 1 coefficients with respect to the second one"
    end    

const POLY_NAMES_TYPES_DICT = Base.ImmutableDict(
        :trig => :TrigPoly, 
        :leg => :LegPoly,
        :stand => :StandPoly ,
        :chebT => :ChebPoly,
        :bernstein => :BernsteinPoly,
        :bernsteinsym => :BernsteinSymPoly
    )
    for (_poly_name, _PolyType) in  POLY_NAMES_TYPES_DICT
        x = String(_poly_name)
         @eval struct $_PolyType{N,T} <: AbstractPoly{N,T,Symbol($x)}
                coeffs::MVector{N,T}
                $_PolyType(x::Union{NTuple{N,T},M}) where M <: StaticVector{N,T} where {T,N} = new{N,T}(MVector(x))
        end
        @eval  function $_PolyType(x::AbstractVector{T}) where T 
                    N = length(x)
                    $_PolyType(SVector{N}(x))
                end       
        @eval (::Type{$_PolyType{N,T}})(x::Union{StaticVector{N,T} , NTuple{N,T}})  where {N,T} = $_PolyType(x)
        @eval (::Type{$_PolyType{T}})(x::Union{StaticVector{N,T} , NTuple{N,T}})  where {N,T} = $_PolyType(x)
        @eval (::Type{$_PolyType{N,T}})()  where {N,T} = $_PolyType(ntuple(_->zero(T),N))
        @eval function (::Type{$_PolyType{N,T}})(x::AbstractVector{T})  where {N,T}
                @assert N == length(x) "Incorrect vector size"
                @assert isa(T, DataType) && T <: Number "Wrong data type"
                return $_PolyType(x)
            end
        @eval function (::Type{$_PolyType{N}})(x::AbstractVector{T})  where {N,T}
                @assert isa(N,Int) "data parameter {N} must be integer"
                @assert N == length(x) "Incorrect vector size"
                return $_PolyType(x)
        end
        @eval function derivative(p::T) where {T<: $_PolyType{N,Q}} where {N,Q}
                    p  |> derivative_coefficients  |> $_PolyType
              end

    end

    bases_folder = joinpath(@__DIR__(),"bases")
    include(joinpath(bases_folder,"stand_basis.jl"))
    include(joinpath(bases_folder,"bernstein_basis.jl"))
    include(joinpath(bases_folder,"chebyshev_basis.jl"))
    include(joinpath(bases_folder,"trig_basis.jl"))
    include(joinpath(bases_folder,"legendre_basis.jl"))
 
    #include(joinpath(bases_folder,"_basis.jl"))

    Base.copy(p::AbstractPoly) = typeof(p)(p.coeffs)
    # derivatives StandardBasis

    struct ScaledPolynomial{Ptype,Xmin,Xmax}
        poly::Ptype
        xmin::Xmin
        xmax::Xmax
        function ScaledPolynomial(::Type{PolyType}, coeffs::Union{NTuple{P,T},AbstractVector{T}}, xmin::Xmin, xmax::Xmax) where {PolyType <: AbstractPoly,P,T,Xmin,Xmax}
            poly = PolyType(coeffs)
            Ptype = typeof(poly)
            @assert xmin < xmax "xmin must be smaller than xmax"
            new{Ptype,Xmin,Xmax}(poly,xmin,xmax)
        end
        ScaledPolynomial(p::P; xmin = left_scaler(), xmax = right_scaler()) where {P <: AbstractPoly} =
            new{P,typeof(xmin),typeof(xmax)}(p,xmin,xmax)
    end
    const AnyPoly{N,T,V} = Union{ScaledPolynomial{<:AbstractPoly{N,T,V},<:Any,<:Any},AbstractPoly{N,T,V}}

            """
        (sp::ScaledPolynomial{P,T})(x::T) where {P,T}

    When calling ScaledPolynomial on argument, it normalizes its input than calls on normalized 
    """
    (sp::ScaledPolynomial)(x) = eval_poly(sp, x)
    eval_poly(p::ScaledPolynomial, x)   = scale_x_to_ξ(x, p) |> p.poly
    eval_scaled_poly(p::ScaledPolynomial, x, xmin, xmax) =  eval_scaled_poly(p.poly , x , xmin , xmax)

    """
        basis_values(p, x)

    Return `(indices, values)` for the basis functions contributing at `x`.
    `values[j]` corresponds to coefficient `indices[j]`. Global polynomial
    bases return all indices; local bases such as B-splines may return only the
    nonzero local support.
    """
    function basis_values(p::AbstractPoly{N}, x) where N
        return (indices=1:N, values=ntuple(N) do i 
                                                 eval_monomial(p, i - 1, x)
                                              end
            )
    end

    basis_values(p::ScaledPolynomial, x) = basis_values(p.poly, scale_x_to_ξ(x, p))

    """
        coefficient_gradient(p, x)

    Return the gradient of the polynomial value at `x` with respect to its
    coefficients. The returned vector contains the basis values in coefficient
    order, so it is also the derivative of `eval_with_coeffs(p, coefficients, x)`
    with respect to `coefficients`.

    For a `ScaledPolynomial`, `x` is mapped to the polynomial's reference
    interval before the basis values are evaluated.
    """
    function coefficient_gradient(p::Union{AbstractPoly,ScaledPolynomial,BSplinePoly}, x::Number)
        basis = basis_values(p, x)
        gradient = fill(zero(eltype(basis.values)), parnumber(p))
        @inbounds for j in eachindex(basis.values)
            gradient[basis.indices[j]] = basis.values[j]
        end
        return gradient
    end
    function coefficient_gradient!(g::AbstractVector{T} , p::Union{AbstractPoly,ScaledPolynomial,BSplinePoly}, x::Number) where T
        basis = basis_values(p, x)
        @assert length(g) == parnumber(p) "gradient vector must have the same length as the polynomial's coefficient vector"
        @inbounds for j in eachindex(basis.values)
            g[basis.indices[j]] = T(basis.values[j])
        end
        return g
    end
    function coefficient_jacobian!(J::AbstractMatrix{Q} , p::AnyPoly{N , T }, 
                                            x::AbstractVector) where {Q , N , T}
        # this not gonna work on splines 
        @assert size(J, 1) == length(x) "Jacobian matrix must have the same number of rows as the length of x"
        @assert size(J, 2) == N "Jacobian matrix must have the same number of columns as the polynomial's coefficient vector"
        @inbounds for ii in eachindex(x)
                    for j in 1:N
                        J[ii, j] = eval_monomial(p, j - 1, x[ii])
                    end
                end
        return J
    end
    function coefficient_jacobian( p::AnyPoly{N , T }, 
                                            x::AbstractVector{Q}) where {Q , N , T}
        # this not gonna work on splines 
        J = similar(x, Q, length(x), N) 
        return coefficient_jacobian!(J, p, x)
    end
    function coefficient_jacobian(p::AnyPoly{N, T}, x::SVector{M, Q}) where {N, T, M, Q}
        vals = ntuple(Val(N * M)) do i
             ii , j = Tuple(CartesianIndices((M, N))[i])
            eval_monomial(p, j - 1, x[ii])
        end
        return SMatrix{M, N}(vals)
    end
    """
        eval_with_coeffs(p, new_coeffs, x)

    Evaluate `p` at `x` using `new_coeffs` instead of the coefficients stored in
    `p`. The coefficient vector must have the same length as the polynomial's
    coefficient vector. Its element type is preserved by the evaluation, so
    `new_coeffs` may contain values such as `ForwardDiff.Dual` without changing
    or mutating `p`.

    For a `ScaledPolynomial`, `x` is first mapped to the polynomial's reference
    interval. The method uses [`basis_values`](@ref), so local bases only need
    to evaluate functions with nonzero support at `x`.
    """
    function eval_with_coeffs(p::Union{AbstractPoly,ScaledPolynomial,BSplinePoly}, new_coeffs::AbstractVector, x)
        n = parnumber(p)
        length(new_coeffs) == n || throw(DimensionMismatch(
            "expected $n coefficients, received $(length(new_coeffs))"))
        basis = basis_values(p, x)
        isempty(basis.values) && return zero(eltype(new_coeffs))

        value = zero(new_coeffs[first(basis.indices)] * first(basis.values))
        @inbounds for j in eachindex(basis.values)
            value += new_coeffs[basis.indices[j]] * basis.values[j]
        end
        return value
    end

    left_scaler(p::ScaledPolynomial) = p.xmin
    right_scaler(p::ScaledPolynomial) = p.xmax
    scalers(p::ScaledPolynomial) = p.xmin,p.xmax
    scale_span(p::ScaledPolynomial) = p.xmax - p.xmin
    coeffs(sp::ScaledPolynomial) = coeffs(sp.poly)

    function derivative(sp::ScaledPolynomial)
        p_der = derivative(sp.poly)
        span = scale_span_ξ_by_x(sp)
        p_der.coeffs .*= span
        return ScaledPolynomial(p_der , xmin = left_scaler(sp) , xmax = right_scaler(sp))
    end

    function derivative!(p_der::ScaledPolynomial, p::ScaledPolynomial)
            (left_scaler(p_der) == left_scaler(p) && right_scaler(p_der) == right_scaler(p))|| error("polynomials must be of the same scaling")
            span = scale_span_ξ_by_x(p)
            derivative!(p_der.poly, p.poly)
            p_der.poly.coeffs .*= span
            return p_der
    end
        """
        scale_x_to_ξ(x,x_min,x_max)

    Takes x supposing it is scaled from x_min to x_max and scales it 
    to default scaling from $(left_scaler()) to $(right_scaler())
    """
    scale_x_to_ξ(x, x_min, x_max) = left_scaler() + scale_span() * (x - x_min)/(x_max - x_min) 
    scale_ξ_to_x(ξ, x_min, x_max) = x_min +  (x_max - x_min) * (ξ - left_scaler())/scale_span()

    scale_span_x_by_ξ(p::ScaledPolynomial) = scale_span(p)/scale_span()
    scale_span_ξ_by_x(p::ScaledPolynomial) = scale_span()/scale_span(p)

    scale_x_to_ξ(x, p::ScaledPolynomial) = scale_x_to_ξ(x, p.xmin, p.xmax)
    scale_ξ_to_x(ξ, p::ScaledPolynomial) = scale_ξ_to_x(ξ, p.xmin, p.xmax)


    const AnyPoly{N,T,V} = Union{ScaledPolynomial{<:AbstractPoly{N,T,V},<:Any,<:Any},AbstractPoly{N,T,V}}
    """
        scale_x_to_ξ(x::AbstractVector)

    Maps all elements of vector x to fit in range $(LEFT_SCALER)...$(RIGHT_SCALER)
    Creating a copy, returns xmin and xmax of the initial vector
    """
    function scale_x_to_ξ(x::AbstractVector)
        ξ  = copy(x)
        return scale_x_to_ξ!(ξ)
    end
    function scale_x_to_ξ(x::Union{StaticVector , NTuple}) 
        x_min, x_max = extrema(x)
        s= scale_span()/(x_max - x_min)
        a = left_scaler()
        x_new = @.  s*(x - x_min) + a
        return (x_new , x_min, x_max)   
    end
    function scale_x_to_ξ!(x)
        x_min, x_max = extrema(x)
        s= scale_span()/(x_max - x_min)
        a = left_scaler()
        @. x  = s*(x - x_min) + a
        return (x , x_min, x_max)    
    end
    """
        scale_ξ_to_x(normalized_x::AbstractVector, x_min,x_max)

    Creates normal vector from one created with [`scale_x_to_ξ`](@ref)` function 
    Assumes `normalized_x` as a vector normalized to $(LEFT_SCALER)...$(RIGHT_SCALER)
    preformes the revers operation 
    """
    function scale_ξ_to_x(ξ::AbstractVector, x_min, x_max)
        x = copy(ξ)
        return scale_ξ_to_x!(x, x_min, x_max)
    end
    function scale_ξ_to_x!(ξ, x_min, x_max)
        a = left_scaler()
        s = scale_span()
        @. ξ = x_min + (ξ - a)*(x_max - x_min)/s
        return ξ
    end
        """
        refill!(sp::ScaledPolynomial{Ptype,T},new_coeffs::NTuple{N,T}) where {Ptype <: AbstractPoly{N}} where {N,T}

    Fills polynomial coefficients from `new_coeffs` 
    """
    function refill!(sp::AnyPoly,new_coeffs)
            #@assert parnumber(sp) == N "Incorrect number of coefficients "
            copyto!(coeffs(sp),new_coeffs)
            return nothing
        end
        """
        refill!(sp::ScaledPolynomial{Ptype,T},new_coeffs::NTuple{N,T}, flag) where {Ptype <: AbstractPoly{N}} where {N,T}

    Fills polynomial coefficients by flag, here flag must be range, bitvector or other types which can be used for 
    indexing with the same length as the number of polynomial coefficients 
    """
    function refill!(sp::AnyPoly,new_coeffs, flag)
            v = @view coeffs(sp)[flag]
            copyto!(v , new_coeffs)
            return nothing
        end    
    Base.fill!(p::AnyPoly, v) = fill!(coeffs(p),v)

    const SUPPORTED_POLYNOMIAL_TYPES = Base.ImmutableDict([k=>eval(d) for (k,d) in  POLY_NAMES_TYPES_DICT]...)

    poly_name(::P) where P <: AbstractPoly{N,T,V} where {N,T,V} = V
    poly_name(::Type{P}) where P <: AbstractPoly{N,T,V} where {N,T,V} = V

    poly_degree(::AbstractPoly{N}) where {N} = N - 1
    poly_degree(::Type{P}) where P<:AbstractPoly{N} where {N} = N - 1
    
    parnumber(::AbstractPoly{N,T,V}) where {N,T,V} = N
    parnumber(::ScaledPolynomial{Poly}) where {Poly <: AbstractPoly{N}} where N = N

    """
    polyfit!(p::AnyPoly{N , T}, x::V , y::V) where { V <:AbstractVector{D} } where {N,T,D}

Fits polynomial coefficients to the data x , y only if the entire x vector is within the domain 
of the polynomial see [`is_in_domain`](@ref)
"""
function polyfit!(p::AnyPoly{N , T}, x::V , y::V) where { V <:AbstractVector{D} } where {N,T,D}
        @assert is_in_domain(p, x) "All values of x must be within range"
        M = length(x)
        @assert length(y) == M "x and y must be of the same size"
        Vand = Matrix{D}(undef, M, N)
        _fill_vander!(Vand , p , x)
        refill!(p,Vand\y)
        return p
    end
    function polyfit_unscaled!(p::AnyPoly{N,T}, x::V , y::V) where { V <:AbstractVector{D} } where {N,T,D}
        M = length(x)
        @assert length(y) == M "x and y must be of the same size"
        (xmin , xmax) = extrema(x)
        Vand = Matrix{D}(undef, M, N)
        _fill_vander_unscaled!(Vand , p , x, xmin, xmax)
        refill!(p , Vand\y)
        return p
    end

    polyfit_unscaled(::Type{P}, x , y) where P <: AbstractPoly{N,T} where {N,T} =  polyfit_unscaled!(P() , x , y)
    polyfit(::Type{P}, x , y) where P <: AbstractPoly{N,T} where {N,T} =  polyfit!(P() , x , y)

    vander(p::AnyPoly{N,T} , x::AbstractVector{D}) where {N, D ,T}= begin 
            M = length(x)
            Vand = similar(x , (M , N))#Matrix{D}(undef, M, N)
            _fill_vander!(Vand , p , x)    
            return Vand
    end

    vander(::Type{P} , x)  where P <: AbstractPoly{N,T} where {N,T} = vander(P() , x) 

    is_in_domain(v) = left_scaler() <= minimum(v) && maximum(v) <= right_scaler()

    is_in_domain(p::AnyPoly, v) =  left_scaler(p) <= minimum(v) && maximum(v) <= right_scaler(p)

    """
        VanderMatrix{M <: SMatrix , R <: SMatrix, V <: SVector}
        
    This type stores the Vandemonde matrix (fundamental matrix of basis functions),
    supports various types of internal polynomials 
    Structure VanderMatrix has the following fields:
        v - the matrix itself (each column of this matrix is the value of basis function)
        v_unscaled - version of matrix with unnormalized basis vectors (used for annormalized coefficients of polynomial fitting)
        x_first -  first element of the initial vector 
        x_last  -  the last value of the initial vector
        xi - normalized vector 
        poly_type  - polynomial type name (nothing depends on this name)
    """
    struct VanderMatrix{N,CN,T,NxCN,CNxCN,P} #M <: SMatrix , R <: SMatrix, V <: SVector}
        v::SMatrix{N,CN,T,NxCN} # matrix of approximating functions 
        v_unscaled::SMatrix{N,CN,T,NxCN} # unscaled vandermatrix used to convert fitted parameters if necessarys
        # QR factorization matrices
        Q::SMatrix{N,CN,T,NxCN} 
        R::SMatrix{CN,CN,T,CNxCN}
        x_first::T # first element of the initial array
        x_last::T # normalizing coefficient 
        xi::SVector{N,T} # normalized vector-column 
    end# struct spec
    """
        bern_max(::VanderMatrix{N,CN,T,NxCN,CNxCN,P}) where {N,CN,T,NxCN,CNxCN,P<:BernsteinPoly{CN}}

    Returns a vector of maximal values of Bernstein basis polynomial basis for particular VanderMatrix
    """
    bern_max_values(::VanderMatrix{N,CN,T,NxCN,CNxCN,P}) where {N,CN,T,NxCN,CNxCN,P<:Union{BernsteinPoly{CN},BernsteinSymPoly{CN}}} = [bern_max(P,i)[1] for i in 0:CN-1]
    bern_max_locations(::VanderMatrix{N,CN,T,NxCN,CNxCN,P}) where {N,CN,T,NxCN,CNxCN,P<:Union{BernsteinPoly{CN},BernsteinSymPoly{CN}}} = [bern_max(P,i)[2] for i in 0:CN-1]

    """
        VanderMatrix(x::StaticArray{Tuple{N},T,1},
                        Poly::Type{P} # = StandPoly{CN}
                        ) where {N, T, P <:AbstractPoly{CN,PN}} where {CN,PN}

    Input: 
        x  - vector of independent variables (coordinates)
        Val(CN) - vandermatrix column size (degree of polynomial + 1)
        poly_type - polynomial type name, must be member of SUPPORTED_POLYNOMIAL_TYPES

    """
    function VanderMatrix(x::Union{StaticVector{N , T} , NTuple{N , T}},
                                                poly_obj::P #  e.g. BernsteinSymPoly{CN , DT} of ScaledPolynomial{BernsteinSymPoly{CN , DT} } 
                                                ) where {N, T, P <:AnyPoly{CN , DT}}  where {CN , DT}
                # N - number of rows, CN - number of columns
                @assert N >= CN "Degree of polynomial must be less or equal the length og x"
                (_xi,x_first,x_last) = scale_x_to_ξ(x)
                V = Matrix{T}(undef , N , CN) 
                Vunscled= Matrix{T}(undef , N , CN)  # T{length(x)}(MVector{length(x)}(x))
                fill!(poly_obj, zero(DT))
                _fill_vander!(V, poly_obj , _xi)
                internal_poly = P  <: AbstractPoly ? poly_obj : poly_obj.poly 
                _fill_vander_unscaled!(Vunscled, internal_poly , x,  x_first, x_last)

                NxCN =  N * CN     
                MatrixType  = SMatrix{N, CN, T,NxCN}
                CNxCN =  CN * CN
                RMatrixType = SMatrix{CN, CN, T,CNxCN}
                VectorType = SVector{N,T}
                _V = MatrixType(V)
                (Q,R) = qr(_V)

                VanderMatrix{N,CN,T,NxCN,CNxCN,P}(_V,# Vandermonde matrix
                    MatrixType(Vunscled), # unnormalized vandermatrix
                    MatrixType(Q),
                    RMatrixType(R),
                    x_first, # first element of the initial array
                    x_last, # normalizing coefficient 
                    VectorType(_xi),  
                )
    end
    poly_name(::VanderMatrix{N,CN,T,NxCN,CNxCN,P}) where {N,CN,T,NxCN,CNxCN,P} = poly_name(P)
    """
    _fill_vander!(V , poly_obj::AnyPoly{N , T} , xi::Union{AbstractVector{D} , NTuple{NX , D}}) where {NX , N,  D , T}

Function to fill the matrix V columns from polynomial 
with argument vector xi 
"""
    function _fill_vander!(V, poly_obj, xi::Union{AbstractVector{D} , NTuple{NX , D}}) where {NX , D}
        n = parnumber(poly_obj)
        @assert size(V,2) == n "wrong size"
        @assert size(V,1) == length(xi) "wrong size"
        @inbounds for (row, x) in enumerate(xi)
                        fill!(view(V, row, :), zero(eltype(V)))
                        basis = basis_values(poly_obj, x)
                        for j in eachindex(basis.values)
                            V[row, basis.indices[j]] = basis.values[j]
                        end
                  end
        return V
    end
    
    function _fill_vander_unscaled!(V::AbstractMatrix{D} , p::AbstractPoly{N,T}, xi::Union{AbstractVector{D} , NTuple{NX , D}} , xmin , xmax) where {NX , N, T, D }
        @assert size(V,2) == N "wrong size"
        @assert size(V,1) == length(xi) "wrong size"
        VW = @views eachcol(V)
        fill!(p, zero(T))
        #f = Base.Fix1(eval_scaled_poly,p)
        @inbounds for (i,col) ∈ enumerate(VW)
            coeffs(p)[i] = one(T)                             
            @. col = eval_scaled_poly(p, xi, xmin, xmax)
            coeffs(p)[i] = zero(T)
        end  
        return V
    end
    """
        is_the_same_x(v::VanderMatrix,x::AbstractVector)

    Checks if input `x` is the same as the one used for VanderMatrix creation
    """
    function is_the_same_x(vander::VanderMatrix{N,CN,T},x::AbstractVector{T}) where {N,CN,T}
        (length(x) == N && issorted(x) ) || return false
        x_f = first(x)
        vander.x_first == x_f || return false
        x_l = last(x)
        vander.x_last == x_l || return false
        for i in 1:N 
            x[i] == scale_ξ_to_x(vander.xi[i], x_f, x_l)  || return false
        end
        return true
    end
    """
        *(V::VanderMatrix,a::AbstractVector)

    VanderMatrix object can be directly multiplyed by a vector
    """
    Base.:*(V::VanderMatrix,a::AbstractVector) =V.v*a 
    """
        polyfit(V::VanderMatrix{N,CN,T},x::VT,y::VT) where {N,CN,T<:Number,VT<:Vector{T}}

    Fits data x - coordinates, y - values using the VanderMatrix
    basis function (this coefficients for normalized x-vector)

Input:
    x - coordinates, [Nx0]
    y - values, [Nx0]
returns tuple with vector of polynomial coefficients, values of y_fitted at x points
and the norm of goodness of fit     
    """
    function polyfit(V::VanderMatrix{N , CN , T , NxCN , CNxCN , P} , x::VT , y::VT) where {N , NxCN, CNxCN , CN , P , T <: Number , VT <: AbstractVector{T}}
        @assert is_the_same_x(V,x)  "Polyfit using vandermatrix works only for fixed x vector"
        y_fit = similar(y)
        a =SVector{CN,T}(V.R\(transpose(V.Q)*y)) # calculating pseudo-inverse
        mul!(y_fit, V.v , a)
        #=
            _p = polyfit(P , x , y)
            a = SVector{CN,T}( coeffs(_p) )
            y_fit  = _p.(x)
        =#
        goodness_fit = norm(y .- y_fit)
        return  (a, y_fit, goodness_fit) 
    end
    """
    polyfit_unscaled(V::VanderMatrix{N,CN,T},x::VT,y::VT) where {N,CN,T<:Number,VT<:Vector{T}}

Fits data x - coordinates, y - values using the VanderMatrix
basis function (coefficients for unnormalized x-vector)

Input:
    x - coordinates, [Nx0]
    y - values, [Nx0]
returns tuple with vector of polynomial coefficients, values of y_fitted at x points
and the norm of goodness of fit  
"""
function polyfit_unscaled(V::VanderMatrix{N , CN , T} , x::VT , y::VT) where {N , CN , T<:Number , VT<:Vector{T}}
        is_the_same_x(V,x) 
        (Q,R) = qr(V.v_unscaled)
        a =SVector{CN,T}(R \ transpose(Q) * y)# calculating pseudo-inverse
        mul!(y_fit  ,  V.v_unscaled , a)
        goodness_fit = norm(yi .- y_fit)
        return  (a, y_fit, goodness_fit) 
    end




    scale_ξ_to_x(V::VanderMatrix) = Vector(scale_ξ_to_x.(V.xi, V.x_first , V.x_last))


    @recipe function f(m::Union{AbstractPoly,ScaledPolynomial})
        minorgrid--> true
        gridlinewidth-->2
        dpi-->600
        return t->m.(t)
    end


    #p = plot(title = "Monomials",legend=:top,legend_columns=2, background_color_legend=RGBA(1, 1, 1, 0.0),foreground_color_legend=nothing)
    @recipe function f(V::VanderMatrix{N,CN,T,NxCN,CNxCN,P}; infill = true) where {N,CN,T,NxCN,CNxCN,P}
        for (i,c) in enumerate(eachcol(V.v))
            @series begin 
                label:="$(i)"    
                linewidth:=2
                legend := :top
                legend_columns :=2

                foreground_color_legend :=nothing
                if infill
                    fillrange:=0
                    fillalpha:=0.3
                end
                markershape:=:none
                (V.xi, c)
            end
        end
    end
end