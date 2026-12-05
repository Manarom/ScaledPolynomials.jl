using ScaledPolynomials
using Test
using StaticArrays, Test, BenchmarkTools, LinearAlgebra, Test
using Polynomials
using SpecialPolynomials
using LegendrePolynomials
using ChainRulesCore
using ForwardDiff
using BSplineKit


show_title(st) = begin 
    println("-------------------------------------")
    println(st)
    println("-------------------------------------")
end
show_subtitle(st,n = 1) = begin
    sh = mapreduce(_-> "==",*,1 : n)
    println("$sh > $(string(st))")
end

is_show_benchmarks = get(ENV, "CI" ,"false") == "false"

@testset "ScaledPolynomials" begin

        a = (0.1,-0.5,0.4,-1.0 , 20.0 , 45.6 , -1.5 , -100.0)
        N = length(a)
        show_title("Testing polynomials evaluation:")
        for x_i in (0.2 , 0.4 , -0.5 , 0.9)
            @test Polynomials.Polynomial(a)(x_i) ≈ ScaledPolynomials.StandPoly(a)(x_i)
            @test  Polynomials.ChebyshevT(a)(x_i) ≈ ScaledPolynomials.ChebPoly(a)(x_i)
            @test  LegendrePolynomials.Pl(x_i , 3) ≈ ScaledPolynomials.LegPoly((0.0, 0.0, 0.0, 1.0))(x_i)
            @test  LegendrePolynomials.Pl(x_i , 2) ≈ ScaledPolynomials.LegPoly((0.0, 0.0, 1.0, 0.0))(x_i)
            @test  LegendrePolynomials.Pl(x_i , 1) ≈ ScaledPolynomials.LegPoly((0.0, 1.0, 0.0, 0.0))(x_i)
            @test  LegendrePolynomials.Pl(x_i , 0) ≈ ScaledPolynomials.LegPoly((1.0, 0.0, 0.0, 0.0))(x_i)
            @test  SpecialPolynomials.Bernstein{N - 1}(a)(x_i) ≈ ScaledPolynomials.BernsteinPoly(a)(x_i)
        end    
        a = [1.0 , 22.0 , 3.0 , 4.56 , 3.51]
        N = length(a)
        x = range(-1.0,1.0,10)
        show_subtitle("Testing polynomial derivative coefficients and benchmarking the evaluation speed")
        for (TestPolyType,CheckPolyType) in zip((SpecialPolynomials.Bernstein{N - 1},
                                SpecialPolynomials.Chebyshev,
                                SpecialPolynomials.Legendre ), (ScaledPolynomials.BernsteinSymPoly, 
                            ScaledPolynomials.ChebPoly, ScaledPolynomials.LegPoly))
                show_subtitle("Testing  $(CheckPolyType)", 2)
                b_test = TestPolyType(a)
                b_der_test = Polynomials.derivative(b_test)
                b_pw = CheckPolyType(a)
                b_der = ScaledPolynomials.derivative(b_pw)
                if is_show_benchmarks
                    show_subtitle("$(TestPolyType)(x) evaluation: ", 3)
                    @btime $b_test(0.5)
                    show_subtitle(" $(CheckPolyType)(x) evaluation: ", 3)
                    @btime $b_pw(0.5)
                end
                show_subtitle("derivative( $(TestPolyType) ) evaluation: ",3)
                is_show_benchmarks && @btime $Polynomials.derivative($b_test)
                show_subtitle("derivative( $(CheckPolyType) ) evaluation: ",3)
                is_show_benchmarks && @btime $ScaledPolynomials.derivative($b_pw)

                if ~(TestPolyType <: SpecialPolynomials.Bernstein)
                    @test norm(ScaledPolynomials.coeffs(b_der) .- b_der_test.coeffs)≈ 0 atol = 1e-12
                else # BErnstein basis scaled from 0 to  1
                    @test norm(ScaledPolynomials.coeffs(b_der) .- b_der_test.coeffs./2)≈ 0 atol = 1e-12
                end

        end

        x = collect(range(-1.0,1.0,100))
        a = (1.0,22.0,3.0,4.56,3.51)
        show_title("Default scaling polynomial derivative evaluation test:")
        for CheckPolyType in (ScaledPolynomials.BernsteinSymPoly, ScaledPolynomials.StandPoly, 
                                    ScaledPolynomials.ChebPoly, ScaledPolynomials.LegPoly,
                                     ScaledPolynomials.TrigPoly)

            show_subtitle("Cheking the derivative for $CheckPolyType")
            pw_poly = CheckPolyType(a)
            pw_poly_vals = pw_poly.(x)
            is_trig = CheckPolyType <: ScaledPolynomials.TrigPoly

            s_fit = Polynomials.fit(Polynomials.Polynomial, x, pw_poly_vals, is_trig ? 20 : ScaledPolynomials.poly_degree(pw_poly)) 
    
            s_der = Polynomials.derivative(s_fit)
            pw_poly_der = ScaledPolynomials.derivative(pw_poly)
            @test norm(s_der.(x) .- pw_poly_der.(x)) ≈ 0 atol= is_trig ? 1e-10 : 1e-12 # need to chenge the accuracy for trig because of bad fitting
        end


        #Scaled polynomial derivatives
        x_unscaled = collect(200.0:0.1:2000.0)
        a = (1.0,22.0,3.0,4.56,3.51)
        (x_scaled,x_min,x_max) = ScaledPolynomials.scale_x_to_ξ(x_unscaled)

        p_scaled = ScaledPolynomials.ScaledPolynomial(ScaledPolynomials.ChebPoly, a,  x_min, x_max)
        y_values = p_scaled.(x_unscaled)
        p_scaled_der = ScaledPolynomials.derivative(p_scaled)
        pp = Polynomials.fit(Polynomials.Polynomial,x_unscaled, y_values, length(a) - 1)
        y_der_test = Polynomials.derivative(pp).(x_unscaled)

        show_title("Scaled polynomial derivative evaluation test ")
        for CheckPolyType in (ScaledPolynomials.BernsteinSymPoly, ScaledPolynomials.StandPoly, ScaledPolynomials.ChebPoly , ScaledPolynomials.LegPoly)
            show_subtitle("Cheking the derivative for $CheckPolyType")
            p_scaled = ScaledPolynomials.ScaledPolynomial(CheckPolyType, a,  x_min, x_max)
            y_values = p_scaled.(x_unscaled)
            @test norm(y_values .- CheckPolyType(a).(x_scaled)) ≈ 0.0 atol =1e-12
            # 
            pp = Polynomials.fit(Polynomials.Polynomial,x_unscaled, y_values, length(a) - 1)
            y_der_test = Polynomials.derivative(pp).(x_unscaled)

            p_scaled_der = ScaledPolynomials.derivative(p_scaled)

            @test norm( p_scaled_der.(x_unscaled) .- y_der_test ) ≈ 0.0 atol = 1e-12

        end
        println("-------------------------------------")
end

@testset "ChainRulesCore" begin
    for P in (ScaledPolynomials.BernsteinSymPoly, ScaledPolynomials.BernsteinPoly)
        p = P((1.0, 2.0, 3.0))
        dp = Tangent{typeof(p)}(; coeffs=(1.0, 0.0, 0.0))

        y, dy = ChainRulesCore.frule((dp, 1.0), p, 0.25)
        @test y ≈ p(0.25)
        @test dy ≈ 1.0 * ScaledPolynomials.derivative(p)(0.25) +
                    1.0 * (ScaledPolynomials.eval_monomial(p, 0, 0.25))

        y, pullback = ChainRulesCore.rrule(p, 0.25)
        dp_out, dx = pullback(1.0)
        @test y ≈ p(0.25)
        @test dx ≈ ScaledPolynomials.derivative(p)(0.25)

        sp = ScaledPolynomials.ScaledPolynomial(P, (1.0, 2.0, 3.0), -2.0, 4.0)
        dsp = Tangent{typeof(sp)}(; poly=Tangent{typeof(sp.poly)}(; coeffs=(1.0, 0.0, 0.0)), xmin=ZeroTangent(), xmax=ZeroTangent())

        y_scaled, dy_scaled = ChainRulesCore.frule((dsp, 1.0), sp, 0.25)
        @test y_scaled ≈ sp(0.25)
        @test isfinite(dy_scaled)

        y_scaled, pullback_scaled = ChainRulesCore.rrule(sp, 0.25)
        dsp_out, dx_scaled = pullback_scaled(1.0)
        @test y_scaled ≈ sp(0.25)
        @test isfinite(dx_scaled)
    end
end

@testset "Basis monomial evaluation" begin
    x = 0.25
    @test [ScaledPolynomials.eval_monomial(ScaledPolynomials.StandPoly((0.0,)), k, x) for k in 0:3] ≈ [1.0, x, x^2, x^3]
    @test [ScaledPolynomials.eval_monomial(ScaledPolynomials.ChebPoly((0.0,)), k, x) for k in 0:3] ≈ [1.0, x, 2x^2 - 1, 4x^3 - 3x]
    @test [ScaledPolynomials.eval_monomial(ScaledPolynomials.LegPoly((0.0,)), k, x) for k in 0:3] ≈ [1.0, x, (3x^2 - 1) / 2, (5x^3 - 3x) / 2]
    @test [ScaledPolynomials.eval_scaled_monomial(ScaledPolynomials.StandPoly((0.0,)), k, x, 0.0, 1.0) for k in 0:3] ≈ [1.0, x, x^2, x^3]
    @test [ScaledPolynomials.eval_scaled_monomial(ScaledPolynomials.ChebPoly((0.0,)), k, 0.5, 0.0, 1.0) for k in 0:3] ≈ [1.0, 0.0, -1.0, 0.0]
    @test [ScaledPolynomials.eval_scaled_monomial(ScaledPolynomials.LegPoly((0.0,)), k, 0.5, 0.0, 1.0) for k in 0:3] ≈ [1.0, 0.0, -0.5, 0.0]
end

@testset "ForwardDiff coefficient evaluation" begin
    x = 0.3
    coefficients = [1.0, -0.5, 0.25, 2.0]
    polys = (
        ScaledPolynomials.StandPoly(coefficients),
        ScaledPolynomials.ChebPoly(coefficients),
        ScaledPolynomials.LegPoly(coefficients),
        ScaledPolynomials.BernsteinSymPoly(coefficients),
        ScaledPolynomials.TrigPoly(coefficients),
    )

    for poly in polys
        coefficient_gradient = ForwardDiff.gradient(
            c -> ScaledPolynomials.eval_with_coeffs(poly, c, x), coefficients)
        expected = [ScaledPolynomials.eval_monomial(poly, i - 1, x) for i in eachindex(coefficients)]
        @test coefficient_gradient ≈ expected
        @test coefficient_gradient ≈ ScaledPolynomials.coefficient_gradient(poly, x)
        @test ScaledPolynomials.coeffs(poly) == coefficients
    end

    poly = ScaledPolynomials.ScaledPolynomial(ScaledPolynomials.ChebPoly(coefficients); xmin=-2.0, xmax=4.0)
    scaled_gradient = ForwardDiff.gradient(
        c -> ScaledPolynomials.eval_with_coeffs(poly, c, x), coefficients)
    ξ = ScaledPolynomials.scale_x_to_ξ(x, poly)
    expected_scaled = [ScaledPolynomials.eval_monomial(poly.poly, i - 1, ξ) for i in eachindex(coefficients)]
    @test scaled_gradient ≈ expected_scaled
    @test scaled_gradient ≈ ScaledPolynomials.coefficient_gradient(poly, x)
end

@testset "Vandermonde basis fill" begin
    x = [-0.75, 0.0, 0.6]
    coefficients = [1.0, -2.0, 0.5]
    for P in (ScaledPolynomials.StandPoly, ScaledPolynomials.ChebPoly,
              ScaledPolynomials.LegPoly, ScaledPolynomials.BernsteinSymPoly,
              ScaledPolynomials.BernsteinPoly, ScaledPolynomials.TrigPoly)
        poly = P(coefficients)
        matrix = zeros(length(x), length(coefficients))
        ScaledPolynomials._fill_vander!(matrix, poly, x)
        expected = [ScaledPolynomials.eval_monomial(poly, degree, point)
                    for point in x, degree in 0:(length(coefficients) - 1)]
        @test matrix ≈ expected
        @test ScaledPolynomials.coeffs(poly) == coefficients
    end
end

@testset "BSplineKit compatibility" begin
    basis = BSplineKit.BSplineBasis(
        BSplineKit.BSplineOrder(4), range(-1.0, 1.0; length=7))
    coefficients = collect(range(0.5, 2.0; length=length(basis)))
    poly = ScaledPolynomials.BSplinePoly(basis, coefficients)
    x = 0.17

    @test poly(x) ≈ BSplineKit.Spline(basis, coefficients)(x)
    @test ScaledPolynomials.coeffs(poly) === coefficients
    @test ScaledPolynomials.parnumber(poly) == length(basis)

    local_basis = ScaledPolynomials.basis_values(poly, x)
    @test local_basis.indices isa UnitRange
    @test length(local_basis.indices) == length(local_basis.values)
    @test sum(local_basis.values) ≈ 1.0

    coefficient_gradient = ForwardDiff.gradient(
        c -> ScaledPolynomials.eval_with_coeffs(poly, c, x), coefficients)
    @test coefficient_gradient ≈ ScaledPolynomials.coefficient_gradient(poly, x)
    @test count(!iszero, coefficient_gradient) <= BSplineKit.order(basis)

    x_gradient = ForwardDiff.derivative(poly, x)
    @test x_gradient ≈ ScaledPolynomials.derivative(poly)(x)

    points = collect(range(-1.0, 1.0; length=9))
    matrix = ScaledPolynomials.vander(poly, points)
    @test matrix * coefficients ≈ poly.(points)
    expected_matrix = reduce(vcat, (
        permutedims(ScaledPolynomials.coefficient_gradient(poly, point))
        for point in points
    ))
    @test matrix ≈ expected_matrix

    fit_points = collect(range(-1.0, 1.0; length=15))
    fit_values = poly.(fit_points)
    fitted_poly = ScaledPolynomials.BSplinePoly(basis, zeros(length(basis)))
    @test ScaledPolynomials.polyfit!(fitted_poly, fit_points, fit_values) === fitted_poly
    @test ScaledPolynomials.coeffs(fitted_poly) ≈ coefficients
    returned_poly = ScaledPolynomials.polyfit(
        ScaledPolynomials.BSplinePoly(basis, zeros(length(basis))), fit_points, fit_values)
    @test ScaledPolynomials.coeffs(returned_poly) ≈ coefficients

    static_points = SVector{15}(fit_points)
    static_vander = ScaledPolynomials.VanderMatrix(static_points, poly)
    @test ScaledPolynomials.is_the_same_x(static_vander, fit_points)
    @test static_vander.v * coefficients ≈ fit_values
    fitted_coefficients, fitted_values, fit_error = ScaledPolynomials.polyfit(
        static_vander, fit_points, fit_values)
    @test fitted_coefficients ≈ coefficients
    @test fitted_values ≈ fit_values
    @test fit_error ≤ 1e-10
end
