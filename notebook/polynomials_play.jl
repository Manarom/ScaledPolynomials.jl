### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ d20e7502-fa03-4448-84f4-dc46acf52c9b
begin 
	import Pkg 
	Pkg.activate(@__DIR__())
	Pkg.instantiate()
	using Revise
	using ScaledPolynomials
	using Plots,StaticArrays,Interpolations,  PlutoUI, LinearAlgebra, PrettyTables, Optimization,OptimizationOptimJL
	using CustomPlutoFunctions
	using ForwardDiff , Zygote , BenchmarkTools
end

# ╔═╡ 14fe8399-7d59-4382-bc53-6e9ae4c05a8c
PlutoUI.TableOfContents(indent=true, depth=4, aside=true)

# ╔═╡ 24becef7-fcad-47a8-8d89-d8641a31738b
plot_common_args = (grid = true, gridlinewidth=3, gridstyle = :dot,minorgrid=true, box = :on, linewidth = 3);

# ╔═╡ 04cafd89-4250-4a12-a370-b381b5ede2b7
html"""
<style>
.plutoui-rangeslider {
		width : 100%;
}
</style>
"""

# ╔═╡ a9906b0b-2462-46f8-81da-d82bd3ef3265
SP = ScaledPolynomials

# ╔═╡ f240500d-1198-49f7-b043-beea86a248c7
md"""
## Bernstein polynomial for constraint optimization

#### Introduction

A common problem in constrained nonlinear optimization is converting nonlinear constraints applied to some function of the optimization variables into box constraints on the optimization variables themselves. Simply, converting nonlinear constraints to box constraints is necessary.

For example, in multiwavelength pyrometry, the measured signal can be approximated as a product of two functions: one (spectral emissivity) is linear with respect to the optimization variables, while the other (`blackbody` thermal emission spectrum) is nonlinear.

`` \vec{b}^*=argmin\{F(\vec{b})\}`` - optimization problem

``F(\vec{b})=\sum_{i=1}^{M}[y_i - I_{bb}(\lambda_i,T) \cdot (\sum_{k=0}^{n}a_k \cdot \phi_k(λ_i))]^2``  - discrepancy function

``\vec{b} = [\vec{a},T]^t`` - optimization variables vector, ``T`` is the temperature,  ``\vec{a}`` - coefficients of emissivity approximation, ``I_{bb}(\lambda_i,T)`` - blackbody thermal emission spectrum, ``y_i``  - measured intensity.

``\epsilon(λ)=\sum_{n=0}^{N-1}a_n \cdot \phi_n(λ)`` - spectral emissivity is a linear combination of some basis functions ``\phi_n(λ)``

There is a physical constraint on the emissivity, which follows from the fact that real object cannot emit more radiation than the blackbody:

``\epsilon(\lambda) \in (0...1)`` for the whole spectral range.

Sometimes, the region of emissivity variation can be narrowed; for example, it may be known that, for a particular material, the emissivity lies within the range of ``[\epsilon_a ... \epsilon_b]``. The question is how to convert the emissivity variation region to the emissivity approximation coefficients ``\vec{a}`` variation.

System of inequalities of contraints on emissivity:  

``\vec{\epsilon_a} \leq \vec{\epsilon} \leq \vec{\epsilon_b}`` (vectors in independent variables space ``R^M``)

Should be somehow converted to inequality constraints on emissivity approximation variables:

``\vec{a_a} \leq \vec{a} \leq \vec{a_b}`` (vector in optimization variables space ``R^N`` !)

This problem can be solved using the Bernstein polynomial basis.

\
"""

# ╔═╡ c8102be0-6f8f-406e-9f18-45f462116602
md"""
#### Matrix form of polynomial approximation

Each polynomial basis has a set of basis functions (monomials):

``\begin{bmatrix} \phi_0(x) , \dots,  \phi_n(x) \end{bmatrix}`` 

E.g. for standard polynomial basis:  ``\phi_k = x^{k}``

Columns of Vandermonde matrix (``V``) are the polynomial basis functions evaluated at coordinates ``x``, thus number of columns in ``V`` is equal to the `degree of polynomial + 1`: 

``V= \begin{bmatrix} \vec{\phi_0} , \dots,  \vec{\phi_n} \end{bmatrix}`` - Vandermonde matrix

\
"""

# ╔═╡ 381fd867-f404-40e5-a270-ae98f50bf9b5
md"Select polynomial basis type for the initial function $(@bind poly_type Select(collect(keys( ScaledPolynomials.SUPPORTED_POLYNOMIAL_TYPES)),default = :stand))"

# ╔═╡ 1b15f3f8-fd8e-43c5-8c21-0b6fca139427
md"Initial function polynomial degree $(@bind polydegree Select(0:30,default = 3))"

# ╔═╡ 81edb295-c20f-47a9-8a6f-d21e475df6a9
begin 
	NPOINTS = 50
	x = SVector{NPOINTS}(collect(range(-1,1,NPOINTS)));
	PolyType =  ScaledPolynomials.SUPPORTED_POLYNOMIAL_TYPES[poly_type]{polydegree + 1,Float64}
	V =  ScaledPolynomials.VanderMatrix(x,PolyType())
	Vbern =  ScaledPolynomials.VanderMatrix(x,ScaledPolynomials.BernsteinSymPoly{polydegree + 1,Float64}())
end;

# ╔═╡ 0dbf180e-8b27-4be7-8747-e424f37e2e50
md" Show infilled ? $(@bind isinfilled CheckBox(default = true))"

# ╔═╡ a6381315-af21-4117-beed-6e3f7b8b8ca9
md"""
The following figure shows basis functions (Vandermonde matrix columns) for polynomial of type **$(poly_type)**
"""

# ╔═╡ c6dfdffe-8dd7-4264-9b75-c435c5bbf941
plot(V; plot_common_args..., infill= isinfilled, title = "Basis functions for $(poly_type) polynomial bassis")

# ╔═╡ e243649b-b920-4ca3-b2f3-6e9b5ada13c9
md"""
### Bernstein polynomial basis

Bernstein polynomial basis of degree ``n`` has the following set of ``n + 1`` basis functions (monomials):

``\beta_{k}^{n}(x) = (\begin{matrix} n \\ k \end{matrix}) x^k(1-x)^{n-k}`` - Bernstein basis function for ``x \in [0...1]`` , ``k \in [0...n]``.

``(\begin{matrix} n \\ k \end{matrix}) = \frac {n!}{(n - k)!k!}``
"""

# ╔═╡ 7d6bf89c-4a52-4ed3-93ba-08c9f972c7a4
md"""
For general case, when ``x \in [a,b]``

``\beta_{k}^{n}(x) = (\begin{matrix} n \\ k \end{matrix}) (\frac {x - a}{b - a})^k(\frac {b-x}{b-a})^{n-k}`` - Bernstein basis function for ``x \in [a...b]`` , ``k \in [0...n]`` 

In the following, all formulas will be provided for ``x \in [0...1]`` basis, because of simplicity, but for calculations, symmetric Bernstein (**bernsteinsym** in selection dropdown) basis (``x \in [-1...1]``) was used because of the ransge ``[-1...1]`` is more natural for other polynomial bases, like Legendre and Chebyshev polynomials
"""

# ╔═╡ d130ca1e-94be-48b3-9c09-956a7a6b6bf4
md"""
##### 2. Each B-monomial has a single maximum with the value and location governed by ``n`` and ``k``.

B-basis function ``\beta_{k}^{n}(x)``  maximum value is ``max(\beta_{k}^{n}(x)) = k^k \cdot n^n \cdot (n-k)^{n-k} \cdot (\begin{matrix} n \\ k \end{matrix})``. It is located  at coordinate:  ``argmax(\beta_{k}^{n}(x)) = \frac{k}{n}``

"""

# ╔═╡ e9e28b59-36a2-406c-8f1e-488140aa9bc8
md"""

##### 3. All B-monomials are positive for all ``x``

"""

# ╔═╡ 9aad3160-fb56-4407-bdb7-f969d2b982a3
md"""

##### 4. The summation over all B-monomials within any B-basis set  gives one for any coordinate ``x``: 
``\Sigma_{k=0}^{n} \beta_{k}^{n}(x) = 1``. 

"""

# ╔═╡ 54e44992-423e-4ebb-92e6-2af89b52e7f7
md"The third property means that each row of **B-basis** Vandermonde matrix sums to one: ``\Sigma_i V[i,:] = 1``, hence ``\Sigma_{i,j} V[i,j] = M`` ,  M is the number of rows (size of x vector)"

# ╔═╡ bb55121f-9e67-446d-bf4f-4fc3dfe48062
md" ``\Sigma_{i,j} V[i,j] =`` $(sum(Vbern.v)) 

Is the summation of B Vandermonde matrix over all values for x with $(length(x))  points (equals to the number of x - points)"

# ╔═╡ 3280488d-efef-4833-ae37-6ea534f50df4
plot([sum(c) for c in  eachcol(Vbern.v)];plot_common_args...,label=nothing, marker = :diamond, title = " Σ of V columns vs column index")

# ╔═╡ facb5dae-3ee9-4380-8c92-0e94c93c84bc
md"""
Now, consider the expantion of function ``f(x)``  in **B-basis** of degree ``n``:

``f(x) = \Sigma_{k=0}^{n} a_k \beta_k^n(x)``

``\vec{f} = V \vec{a}`` - here ``\vec{f}`` is the vector of function values evaluated at ``\vec{x}`` coordinates.
(the least-square solution of this systemof equations is ``\vec{a} = V^{\dagger}\vec{f}``, where ``V^{\dagger}`` is pseudo-inverse)
"""

# ╔═╡ 14ef768c-7039-4f34-862d-f58acf89e7d6
md"""
Bernstein polynomial approximation coefficients:

"""

# ╔═╡ 9b739a11-d8db-4ac5-8ca0-3c564f171431
begin 
md"""
	
	Coefficients of f(x) function, ``f(x) = \Sigma_{k=0}^{n} a_k\phi_k^n``, where n=$(polydegree) and ``\phi_k^n`` are the basis functions for $(poly_type) basis
	
	"""
end

# ╔═╡ 26c7cb69-1f1d-4d53-a8b9-62b25619f440
@bind a CustomPlutoFunctions.multi_values(Slider , ntuple(i->Symbol("a$(i)") , polydegree +1)
,default_values  = ntuple(_->-1:0.001:1 , polydegree +1), defaults=ntuple(_->0.2 , polydegree +1),show_value = true , title="Function to be approximated")

# ╔═╡ 3b475ddd-be05-4c56-9b28-68a808fc6e11
a_real =SVector{polydegree + 1}(values(a));

# ╔═╡ 132a1594-326c-4d48-88ce-b7756656b606
md" Show B-basis fitting $(@bind is_show_bern_coeffs CheckBox(true))"

# ╔═╡ 7e1bcb20-a71a-4e9b-b797-dea6922f4cf8
md" Fix axes limits $(@bind fix_limits CheckBox(false))"

# ╔═╡ edeab52f-317e-42dc-840e-5bedece45dd8
@bind  lim_vals PlutoUI.combine() do Child
md"""
	
``y_{left}`` = $(Child(Slider(-5:1e-2:5,default = 0.0,show_value=true))) 	
``y_{right}`` = $( Child(Slider(-5:1e-2:5,default = 1.0,show_value = true)))
	
"""
end

# ╔═╡ 8c2bdb7c-aad4-4dd7-b6e2-97cf7dce0e56
md"Add noise $(@bind noise_amplitude Slider(0.0:1e-2:1, default =  0.0, show_value = true))"

# ╔═╡ faaa4542-2066-49fc-b978-a6a45a4cca4e
begin 
	y_bern = (1.0 .+ noise_amplitude*rand(NPOINTS)).*(V*a_real)
	sum(eachcol(V.v_unscaled)) # checking normalization
end;

# ╔═╡ 67918393-0efb-4c8a-a291-3d86f7853cce
md"""
##### Figure shows the following plots: 
1. Initial function ``f(x)`` (which is summation of monomials of basis $poly_type of degree $polydegree)
2. The result of ``f(x)`` fitting using B-polynomial basis: ``\Sigma_{k=0}^na_k\beta_k^n``
3. Scattered points are the values of ``a_k`` vs the locations of corresponding monomials ``\beta_k^n``
"""

# ╔═╡ fd446c33-d439-439f-bd0a-f36770856cd2
md" Bernstein fitting basis degree $(@bind bern_degree Select(1:50,default = 10))"

# ╔═╡ eb75c9bd-d3f1-4cd2-bcf1-b53e6f7bed96
md"""
The following table and figure show  $(@bind sub_monomial_degree Select(0:bern_degree))'th B-monomial for B-basis of degree $(bern_degree) fitting using standard basis polynomial
"""

# ╔═╡ 52c7978a-c51b-40ac-9604-0485ff469141
md"""

### Main features of B-polynomial basis:

##### 1. Each B-monomial ``\beta_{k}^{n}(x)`` is a polynomial of degree ``n``. 

Roughly speaking, all B-monomial have the same `units`

The following table shows the coeffieicnts of bernstein monomial fitting with standard basis for B-basis of degree  $(sub_monomial_degree)

"""

# ╔═╡ 1fa31f4b-7ed5-46fa-87ad-e5a4d22d59d6
begin 
	stand_bas = ScaledPolynomials.StandPoly{bern_degree + 1, Float64}
	bern_bas = ScaledPolynomials.BernsteinSymPoly{bern_degree + 1, Float64}()
	VV = ScaledPolynomials.vander(bern_bas , Vector(x))
	standart_basis_bern_monomial_fit_poly = ScaledPolynomials.polyfit(stand_bas,Vector(x),VV[: , sub_monomial_degree + 1])
	
	plot(x,VV[: , sub_monomial_degree + 1],label="Bernstein monomial $(sub_monomial_degree)")
	plot!(x,standart_basis_bern_monomial_fit_poly.(x);plot_common_args...,label = "Standard basis fit")
end

# ╔═╡ bf5df253-2d64-470b-8592-e93a6bcd144a
pretty_table(HTML,transpose(standart_basis_bern_monomial_fit_poly.coeffs) , top_left_string = "Standard basis polynomial fitting",column_labels = ["a_$(i)" for i in 0:ScaledPolynomials.parnumber(standart_basis_bern_monomial_fit_poly) - 1])

# ╔═╡ 67ec5900-5ab4-4b8d-b9ac-7d34a01a7229
begin # bernsteinfit block
	Bern_Type =  ScaledPolynomials.BernsteinSymPoly{bern_degree + 1,Float64}
	#bern_vander_mat = ScaledPolynomials.VanderMatrix(x,Bern_Type())
	bern_fit_poly = ScaledPolynomials.polyfit(Bern_Type,Vector(x),Vector(y_bern))
	ber_max_ocations = ScaledPolynomials.bern_max_locations(bern_fit_poly)
	bern_coeffs = bern_fit_poly.coeffs
	bern_fit = bern_fit_poly.(Vector(x))
end;

# ╔═╡ 0b00c857-aeb8-47ee-a9c2-b94fc32e9fb3
begin 
	function_values_at_bernstein_location = linear_interpolation(x,y_bern)(ber_max_ocations)
	delta = function_values_at_bernstein_location - bern_coeffs
	pretty_table(HTML,hcat(ber_max_ocations,bern_coeffs,function_values_at_bernstein_location,100*delta./function_values_at_bernstein_location) ,column_labels = ["Coordinate", "Bernstein coefficient", "Function value", "delta/F, %"], title = "Bernstein polynomial fitting")
end

# ╔═╡ c0418e2e-a6b6-4af5-a639-6d13952c88de
begin 
	
	ppp = plot(x,y_bern,label = "initial function f(x): $(poly_type) basis degree $(polydegree)")
	!fix_limits || ylims!(ppp,lim_vals)
	
	!is_show_bern_coeffs || begin 
		#plot!(ppp,x,fit_res[2], label = "B-basis fit Σbᵢβᵢ" )
		scatter!(ppp,ber_max_ocations,bern_coeffs;plot_common_args..., label = " aᵢ values located at B-monomials maxima")
	end
	
	ppp
end

# ╔═╡ 4349710e-529b-4036-8986-6140292457c2
md"""
##### It is clearly visible that the values of B-polynomials coefficients tend to the values of function itself!
-----------------------
The oposite is also true, if the initial function is a linear cobination of B-monomials, than the value of function in the vicinity of the corresponding monomial maxima location can be adjusted by adjusting the value of the coefficient (to check - set the polynomial bassis type of the initial function to **bernsteinsym** and use sliders)
"""

# ╔═╡ 9c73d7b0-547a-4577-8655-45a4e13df7a8
md"""

### Bernstein polynomials for constraints mapping

Now, we are going to the main topic - converting a nonlinear constraints to the box-constraints.

The problem is the following:

Fit the polynomial function ``f(\vec{a}, x)``  to the measured data ``y(x)`` with the following constraints:  ``f(\vec{a}, x) \le q(x)`` and ``f(\vec{a},x) \ge g(x)``, where ``\vec{a}`` is the the optimization variables vector, ``x`` is the independent variable,  ``g(x)`` and ``q(x)`` are known nonlinear functions. 

The loss function will be a least-square discrepancy:

``\Phi(\vec{a}) = \Sigma_i (y(x_i) - f(\vec{a},x_i))^2`` - loss function 

In mathematical form this gives:

``\vec{a^*} = argmin(\Phi(\vec{a}))``

Where the feasible region of ``\vec{a}`` is a subject to the following constraints:

``f(\vec{a}, x) \le q(x)``

``f(\vec{a},x) \ge g(x)``

"""

# ╔═╡ 7dfbac39-8e1b-4d88-830f-d18d94ed5e1b
md"""
We will be looking for the function ``f(\vec{a}, x)`` as an expantion in Bernstein basis:

``f(\vec{a},x) = \Sigma_j a_j\beta_j^n`` or in matrix form:  
``\vec{f} = V_{\beta}\cdot \vec{a}``, here ``V_{\beta}`` is Bernstein basis Vendermonde matrix.    

We also expand both ``q(x)`` and ``g(x)`` in Bernstein of the same degree:

``\vec{g} = V_{\beta}\cdot \vec{a}_{lower}``

``\vec{q} = V_{\beta}\cdot \vec{a}_{upper}``

Both ``\vec{a}_{lower}``  and  ``\vec{a}_{upper}`` are known vectors (as far as ``g(x)`` and ``q(x)`` are known functions)

"""

# ╔═╡ 9ddf624d-1e9f-41d9-9dd3-743a2730e89a
md"""
Original problem can now be reformulated in Bernstein basis:

``\vec{a^*} = argmin(\Phi(\vec{a}))``

"""

# ╔═╡ a842e84c-2566-4ef2-8801-2dcd489e2f37
md"""
Bernstein polynomial optimization  with constraints

"""

# ╔═╡ 2b112f46-d59a-42aa-b214-4dc6112a4515
md" Number of real function polynomials coefficients $(@bind N_F Select(3:10 , default = 4))"

# ╔═╡ 6f8071a9-ddce-4e13-8814-b65c2d3f94d4
@bind a_f CustomPlutoFunctions.multi_values(Slider , ntuple(i->Symbol("a$(i)") , N_F) , default_values=ntuple(_->-3:0.001:3 , N_F) , default = 0.2 , show_value = true , title = "actual function ")

# ╔═╡ 32dccd18-3140-446d-b997-8fd01d0dd359
md"Add noise $(@bind demo_data_noise Slider(0.0:1e-2:1, default =  0.8, show_value = true))"

# ╔═╡ 03e2f580-43e2-48d7-8665-670e413af7cf
begin 

	meas_poly = ScaledPolynomials.BernsteinSymPoly(values(a_f))
	r = rand(NPOINTS)
	y_bern_noisy = @. (1.0 + demo_data_noise*r)*meas_poly(x)
	a_f_vect = [ai for ai in a_f]
end

# ╔═╡ 77536c35-1f4a-4e39-b11c-96e99b273f0d
sp_fit = ScaledPolynomials.ScaledPolynomial(ScaledPolynomials.BernsteinSymPoly{N_F,Float64}() , xmin = minimum(x) , xmax=maximum(x));

# ╔═╡ f95b7574-f7d9-44d6-b4c1-bedefbcaad60
md"""

Coefficients of f(x) function lower and upper boundary

"""

# ╔═╡ f7572427-cff3-4292-9fa8-778cad219c27
@bind a_bc CustomPlutoFunctions.multi_values(RangeSlider , ntuple(i->Symbol("a$(i-1)") , N_F) , default_values=ntuple(_->-3:0.001:3 ,N_F)  , default = 0:0.001:0.5 , title="boundaries")

# ╔═╡ 5cfef29e-4687-46b2-89d0-97c7579e198e
md"""
	Select optimizer $(@bind optimizer Select([ParticleSwarm()=>"Particle swarm",NelderMead()=>"Nelder-Mead",LBFGS()=>"LBFGS"] ))
	"""

# ╔═╡ c8f1e2f2-cefb-4009-8c08-2574e1e6846a
md"Use constraints $(@bind is_constraint CheckBox(false))"

# ╔═╡ 46a3593e-9653-49e8-8f11-b39b61176897
begin
	Bound_Type = ScaledPolynomials.BernsteinSymPoly{N_F , Float64}
	v_data = ScaledPolynomials.VanderMatrix(x,Bound_Type())
	#a_f_vect = [a_f...]
	#y_bern_noisy = (1.0 .+ demo_data_noise*rand(NPOINTS)).*(v_data*a_f_vect);

	a_lb_vect =  [first(r) for r in a_bc]
	a_ub_vect =  [last(r) for r in a_bc]


	#a_lb_vect = [a_lb...]
	#a_ub_vect = [a_ub...]
	
	bound_vander_mat = ScaledPolynomials.VanderMatrix(x,Bound_Type())

end;

# ╔═╡ 4ecd7d82-d6ae-46ef-8e4a-1be8d34d3647
function make_differenciable_discr(x, y_m , poly) 
	fun_optim_test(coeffs,_) = begin 
		s = zero(ScaledPolynomials.eval_with_coeffs(poly , coeffs , first(x)))
		@inbounds for (i , xi) in enumerate(x)
			s += (y_m[i] -  ScaledPolynomials.eval_with_coeffs(poly , coeffs , xi))^2
		end
		return s
	end

end

# ╔═╡ a2db8dc8-4456-4dd6-b8b0-31794b7499ee
starting_vector =0.5*(  a_ub_vect .+ a_lb_vect )

# ╔═╡ db4e9ff8-1bb2-4291-9587-9d7a85a5beba
begin 
	fun_optim_test = make_differenciable_discr(x , y_bern_noisy , sp_fit)
	fun_opt = OptimizationFunction(fun_optim_test , AutoForwardDiff())
end

# ╔═╡ 106d13d1-5310-4a9f-a688-778351c56a9f
function solve_proble(fun_opt =fun_opt , starting_vector =starting_vector, is_constraint = is_constraint , lb = a_lb_vect , ub = a_ub_vect  , optimizer = optimizer) 
	#fun_optim = (x,_)  -> sum( t->^(t,2) , y_bern_noisy .- bound_vander_mat*x)
	#, AutoForwardDiff()) 
	
	a_solve = if is_constraint
		 probl = OptimizationProblem(fun_opt, 
	                            starting_vector, nothing,
	                            lb = lb, # both min and max of emissivity should 
	                            ub = ub) # both min and max should be higher than 
			solve(probl,optimizer )
	else
		probl = OptimizationProblem(fun_opt, 
                            starting_vector , nothing) 
			solve(probl,optimizer , f_abstol = 1e-3)
	end
	return a_solve.u
end

# ╔═╡ ff1f8d8d-e33b-4b44-8beb-c1ea4e732d26
a_solve = solve_proble(fun_opt , starting_vector , is_constraint , a_lb_vect , a_ub_vect , optimizer)

# ╔═╡ 76c60a39-9d68-4765-b698-7c1943572be8
begin 
	pp_b = scatter(x,y_bern_noisy,label="data",legendcolumn=3) #1
	
	bern_coeffs_locations = ScaledPolynomials.bern_max_locations(bound_vander_mat)
	
	plot!(pp_b,x,bound_vander_mat*a_lb_vect,label="lower bound",linewidth=3,linecolor=:green)
	
	scatter!(pp_b,bern_coeffs_locations,a_lb_vect,markercolor=:green,label ="lb coeffs", markersize = 6)
	plot!(pp_b,x,bound_vander_mat*a_solve,linewidth=3,label = "fitting results")
	plot!(pp_b,x,bound_vander_mat*a_ub_vect,label="upper bound",linewidth=3,linecolor=:red)
	scatter!(pp_b,bern_coeffs_locations,a_ub_vect;plot_common_args...,markercolor=:red,label ="ub coeffs", markersize = 6)
	scatter!(pp_b,bern_coeffs_locations,a_solve,markercolor=:black,markerstype=:diamond,markersize = 8, label = "fitted aᵢ")
end

# ╔═╡ 6aea3077-0fd9-47ab-8da6-30ef3fc46bda
 pretty_table(HTML,hcat(a_f_vect,a_lb_vect,a_solve,a_ub_vect) ,column_labels = ["Data coeffs", "Lower bound", "Fitted coeffs", "Upper bound"], title = "Constraint optimization")


# ╔═╡ 342c4189-1164-4c0f-a4c9-029c8720caea
if PolyType <: ScaledPolynomials.BernsteinPoly || PolyType <: ScaledPolynomials.BernsteinSymPoly
	ScaledPolynomials.bern_max(PolyType,1)
	ScaledPolynomials.bern_max_values(PolyType())
	ScaledPolynomials.bern_max_locations(PolyType())
end;

# ╔═╡ 8e492f7d-b959-4635-b524-feb48ba5f139
begin 
	NNN = 10
	XXX = SVector{NNN}(collect(range(-1.0,1.0,NNN)))
	V_stand = ScaledPolynomials.VanderMatrix(XXX,ScaledPolynomials.StandPoly{NNN,Float64}())
	V_leg = ScaledPolynomials.VanderMatrix(XXX,ScaledPolynomials.LegPoly{NNN,Float64}())
	V_bern2 = ScaledPolynomials.VanderMatrix(XXX,ScaledPolynomials.BernsteinSymPoly{NNN,Float64}())
	p_spectra = plot()
	for V in (V_stand,V_leg,V_bern2)
		plot!(p_spectra, svd(V.v).S, label = string(ScaledPolynomials.poly_name(V)),linewidth= 3,markersize=8,marker=:auto,markeralpha=0.5)
	end
	title!(p_spectra,"Singular values spectra for various polynomial bases")
	p_spectra
end

# ╔═╡ c082ea74-39b4-4dab-92b0-35aed2cabd86
md" #### Polynomial derivatives"

# ╔═╡ ac89f674-57a1-4560-9c18-e42f502e0c5a
md" ##### Derivatives with respect to argument"

# ╔═╡ d41acb72-8074-4b87-bafc-b63ef63832d9
md"""" 

**ScaledPolynomials.jl** supports both analytical and automatic differentiation 

"""

# ╔═╡ 1c0d98f3-8766-4f43-ae3e-fc34bb09513e
all_polynomial_bases = [last(d) for d in SP.SUPPORTED_POLYNOMIAL_TYPES];

# ╔═╡ 6409fa6d-2b63-49ea-9919-0e180c1e0f53
@bind selected_bases MultiSelect(all_polynomial_bases)

# ╔═╡ 5330dc7f-ca9b-4368-bab9-55e1a7ddd146
begin 
	x_grid = range(-1,1,100)
	x_grid_scaled = range(-10,20,100)
end

# ╔═╡ 56fd52ba-3733-47c7-9f13-933e175fddda
@bind test_N Select(2:10 , default = 4)

# ╔═╡ 06e18f3d-12d9-441a-b2ad-e689dbf5d859
@bind test_poly_coeffs CustomPlutoFunctions.multi_values(Slider , ntuple(i->"a$i", test_N) , default_values=ntuple(_->-10:1e-1:10 , test_N) , defaults =collect(range(1 , 9 , test_N)) ,  show_value = true , title="coeffs")

# ╔═╡ 28e66036-07a9-4247-9a57-c7810abc51b2
begin 
	poly_objs = collect(T(values(test_poly_coeffs))  for T in   selected_bases )
	poly_bjs_ders = collect( SP.derivative(p) for p in poly_objs   )
	scaled_polys = collect( SP.ScaledPolynomial(p , xmin = -10.0 , xmax = 20.0) for p in poly_objs   )
end

# ╔═╡ 31a34e25-646f-45b0-a428-ae775ecb824e
begin 
	der_plot = plot()
	poly_plot = plot()
	for (i , p) in enumerate(poly_objs)
		f_der = Base.Fix1(ForwardDiff.derivative , p)
		f_zyg = Base.Fix1(Zygote.jacobian , p)
		f_z_der(x) = f_zyg(x) |> first |>first
		plot!(poly_plot , x_grid , p.(x_grid);plot_common_args ..., label = String(SP.poly_name(p)) )
		plot!(der_plot , x_grid , f_der.(x_grid) , label =String(SP.poly_name(p))*"FW")
		plot!(der_plot , x_grid , f_z_der.(x_grid) , label =String(SP.poly_name(p))*"ZG")
		p_der = poly_bjs_ders[i]
		scatter!(der_plot , x_grid , p_der.(x_grid) ; plot_common_args... ,  label =String(SP.poly_name(p))*"A")
	end
	title!(poly_plot , "Polynomials values ")
	
end

# ╔═╡ 97f4d664-ba51-4e89-94dc-c9ac83128046
title!(der_plot , "Polynomials derivatives \n, A - analytic, FW - forwarddiff , ZG - Zygote")

# ╔═╡ 9b0d584f-804c-4d58-99b3-9a5fb5d12e10
md"""

#### Derivatives with respect to polynomials coefficients 

Polynomial object strores coefficients together with their type in `MVector` , thus it cannot be used in type promotion AD backend like ForwardDiff, however `ScaledPolynomials` package has a method `eval_with_coeffs(p, new_coeffs, x)`  , this methods ignores polynomial own coefficients and promotes the output type to `new_coeffs` vector eltype. 

"""

# ╔═╡ d243e841-bfc0-4515-8c48-8c242d7073f5
function df(poly , coeffs) 
	dp(x) =  ForwardDiff.gradient( c->SP.eval_with_coeffs(poly , c , x) , coeffs)
end

# ╔═╡ b32e7bc6-3d8f-42a1-8cac-809678a0ce9f
f = df(poly_objs[1] , [1.0 , 2.3 , 4.5 , 7.8])

# ╔═╡ 9b6c17b6-a980-4ba2-9a96-c2da7e4ee1ec
ForwardDiff.gradient(c->SP.eval_with_coeffs())

# ╔═╡ e98a4213-f05f-42c1-a3d1-612cce22abad
 begin 
	 df_a = Base.Fix1(ScaledPolynomials.coefficient_gradient , poly_objs[1])
	 
	 plot(x_grid , df_a.(x_grid))
 end

# ╔═╡ 192ceeef-d5c5-4786-9153-9151727de8df
df_a.(x_grid)

# ╔═╡ 88d63216-f8dc-454f-be8c-874119538d69
begin 
	ggg = zeros(4)
	SP.coefficient_gradient!(ggg , poly_objs[1] , 1.2)
end

# ╔═╡ 07adaccb-38d3-4d71-843f-f2ab2d34f5c8
@benchmark SP.coefficient_gradient!($ggg , $poly_objs[1] , 1.2)

# ╔═╡ cd33ce99-d605-47eb-ac16-3852bccc9631
@benchmark SP.coefficient_gradient($poly_objs[1] , 1.2)

# ╔═╡ 8d10abd9-6122-442e-9132-bad68c149c2c
SP.coefficient_jacobian(poly_objs[1] , SVector((2.3 , 4.5 , 7.8 , 9.9 , 10.1)))

# ╔═╡ e7728d14-43bc-4c9e-b64f-69f5e0dcea55
SP.coefficient_jacobian(poly_objs[1] , [2.3 , 4.5 , 7.8 , 9.9 , 10.1])

# ╔═╡ 28bc39bc-44be-464e-8ed1-da420e269103
@benchmark SP.vander($poly_objs[1] , $(SVector((2.3 , 4.5 , 7.8 , 9.9 , 10.1))))

# ╔═╡ 9d616ba5-1624-4fd7-a114-e63448fdc302
@benchmark SP.coefficient_jacobian($poly_objs[1] , [2.3 , 4.5 , 7.8 , 9.9 , 10.1])

# ╔═╡ a57f5e3c-94f1-489c-a09a-2511384a0eea
@benchmark SP.vander($poly_objs[1] , [2.3 , 4.5 , 7.8 , 9.9 , 10.1])
 

# ╔═╡ deddfeed-dac1-47dd-a2aa-67b16156905f
md"""

As an example of more complicated differentiation lets calculate the jacobian of finite difference Crank-Nicolson scheme step for temperature dependent physical properties 

Stencile has the following form:

``-\frac{1}{2}F_n^kT^{k+1}_{n+1} + T^{k+1}_n (1 + F_n^m ) -\frac{1}{2} F_n^kT^{k+1}_{n-1} =\frac{1}{2}F_n^k T^{k}_{n+1} +  T^{k}_n(1 -  F_n^k) + \frac{1}{2}F_n^kT^{k}_{n-1}+`` 

``+F_{n}^k \phi_{n}^k (T^{k}_{n-1} - T^{k}_{n+1})^2``

``F_n^k =\frac{ \alpha_n^k\Delta t }{\Delta x^2}`` - Fourier number,  ``\alpha_n^k `` - thermal diffusivity

``\phi_n^k = \frac{(\frac{d\lambda}{dT})_n^k}{4\lambda_n^k}`` - nonlinear part

In matrix form

``C^{k}\vec{T}^{k+1} = N^k\vec{T}^k + \vec{b}^k``


``{C}^k = [
\matrix{
1 + F_{1}^k & - \frac{1}{2}F_{1}^k & 0 & \cdots & 0 \cr
-\frac{1}{2}F_{2}^k & 1 + F_{2}^k & -\frac{1}{2}F_{2}^k & \cdots & 0 \cr
0 & -\frac{1}{2}F_{3}^k & 1 + F_{3}^k & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & -\frac{1}{2}F_{N-1}^k \cr
0 & 0 & 0 & -\frac{1}{2}F_{N}^k & 1 + F_{N}^k
}
]``

and

``N^k = [
\matrix{
1 - F_{1}^k & \frac{1}{2}F_{1}^k & 0 & \cdots & 0 \cr
\frac{1}{2}F_{2}^k & 1 - F_{2}^k & \frac{1}{2}F_{2}^k & \cdots & 0 \cr
0 & \frac{1}{2}F_{3}^k & 1 - F_{3}^k & \cdots & 0 \cr
\vdots & \vdots & \vdots & \ddots & \frac{1}{2}F_{N-1}^k \cr
0 & 0 & 0 & \frac{1}{2}F_{N}^k & 1 - F_{N}^k
}
]
``

"""

# ╔═╡ 848476a4-56e2-459a-bb01-b198e28f2357
begin 
	heat_capacity = SP.ScaledPolynomial(SP.BernsteinSymPoly( 2700.0 .*(800.0 , 
															   1000.0 , 1100.0 , 
															 1100.0 , 1100.0)) , xmin = 0.0 , xmax = 1500.0)
	thermal_conductivity = SP.ScaledPolynomial(SP.BernsteinSymPoly( (20.0 , 17.0 , 12.0 , 10.0 , 9.0 , 8.0 , 6.3) ) , xmin = 0.0 , xmax = 1500.0)
	dlam = SP.derivative(thermal_conductivity)
	α_T(t) =thermal_conductivity(t) / heat_capacity(t)
end

# ╔═╡ 3dac3b72-e4b4-4157-a4fc-a85044d35ace
begin 
	t_range = range(0 , 1500 , 1000)
	plot( t_range, 1e-2 * heat_capacity.(t_range) / 2700; plot_common_args... , label  = "Cp ⋅ 10^{-2}")
	plot!( t_range, thermal_conductivity.(t_range); plot_common_args... , label  = "λ")
	plot!( t_range, 1e6*α_T.(t_range); plot_common_args... ,  label  = "α⋅ 10^{6}")
end 

# ╔═╡ 57a3aa69-1df4-449d-a37b-2a8699326dea
function compute_F_phi(tk::AbstractVector{T} , λ , dλ , C , Δt , Δx) where T
	f = T(Δt/(Δx * Δx))
	lt =@. λ(tk)
	F = @.  f * lt/C(tk)
	ϕ = @. 0.25 * dλ(tk)/lt
	return (F , ϕ)
end

# ╔═╡ c71242fc-c32f-43b9-a8ed-7de061cb047d
function CN_step(tk::SVector{P, TS} , λ , C , dλ , T_left::T1, T_right::T2;   Δt = 1e-2 , Δx =                 1e-5) where {P,TS , T1 , T2}
    T = promote_type(TS , T1 , T2)
    
	(F , ϕ) = compute_F_phi(tk , λ , dλ , C , Δt , Δx)
	tk_l = popfirst(F)
	tk_u = pop(F)
    
    zeroT = zero(T)
    oneT = one(T)
    halfT = T(0.5)
    
    d_C  = oneT .+ F
    dl_C = (-halfT) .* tk_l         # F[2:N]
    du_C = (-halfT) .* tk_u        # F[1:N-1]

    #@show typeof(dl_C)
    #@show typeof(d_C)

    d_C  = setindex(d_C,  oneT,  1)
    du_C = setindex(du_C, zeroT, 1)

    d_N  = oneT .- F
    dl_N = halfT .* tk_l
    du_N = halfT .* tk_u
    
    #C_mat = Tridiagonal(dl_C, d_C, du_C) unfortunatel y this doesnt work coz of static vector typing 
    #N = Tridiagonal(dl_N, d_N, du_N)

    C_mat = Tridiagonal(Vector(dl_C), Vector(d_C), Vector(du_C))
    N_mat = Tridiagonal(Vector(dl_N), Vector(d_N), Vector(du_N))


    idx   = SVector{P-2}(2:(P-1))
    b_mid = @. F[idx] * ϕ[idx] * (tk[idx .- 1] - tk[idx .+ 1])^2
    b_vec = vcat(SVector(zeroT), b_mid, SVector(zeroT))

    
    rhs = SVector{P, T}(N_mat * tk + b_vec)

    
    #rhs = N_mat * tk
    rhs = setindex(rhs, T(T_left),  1)
    rhs = setindex(rhs, T(T_right), P)

    return C_mat \ rhs
end

# ╔═╡ 06144962-023f-4549-80c2-cabeeb1e5da3
begin 
tk = @SVector [300.0, 320.0, 450.0, 320.0, 300.0]
u_meas = [305.0 , 297.0]
# 1. State Jacobian J_T (P × P)
J_t = ForwardDiff.jacobian(t -> CN_step(t, thermal_conductivity, heat_capacity, dlam, 300.0, 400.0), tk)


# 3. Boundary input Jacobian J_u (P × 2)
J_u = ForwardDiff.jacobian(
    u -> CN_step(tk,  thermal_conductivity, heat_capacity, dlam,  u[1], u[2]),
    u_meas
)
	
end

# ╔═╡ d9139b78-7506-491c-aa50-e34824647856
J_t * transpose(J_t)

# ╔═╡ 9d197f9f-fcca-4eb0-a0a1-1898bdccbd17
J_u

# ╔═╡ 9d880f01-6b60-4ba8-9de6-bbe9af3fd5ed
@benchmark ForwardDiff.jacobian(t -> CN_step(t, $thermal_conductivity, $heat_capacity, $dlam, 300.0, 400.0), $tk)

# ╔═╡ f3c59944-835a-4c4d-a341-54c6cacbba70
@benchmark CN_step($tk, $thermal_conductivity, $heat_capacity, $dlam, 300.0, 400.0)

# ╔═╡ Cell order:
# ╠═d20e7502-fa03-4448-84f4-dc46acf52c9b
# ╠═14fe8399-7d59-4382-bc53-6e9ae4c05a8c
# ╠═24becef7-fcad-47a8-8d89-d8641a31738b
# ╠═04cafd89-4250-4a12-a370-b381b5ede2b7
# ╠═a9906b0b-2462-46f8-81da-d82bd3ef3265
# ╟─f240500d-1198-49f7-b043-beea86a248c7
# ╟─c8102be0-6f8f-406e-9f18-45f462116602
# ╠═381fd867-f404-40e5-a270-ae98f50bf9b5
# ╟─1b15f3f8-fd8e-43c5-8c21-0b6fca139427
# ╟─81edb295-c20f-47a9-8a6f-d21e475df6a9
# ╟─0dbf180e-8b27-4be7-8747-e424f37e2e50
# ╟─a6381315-af21-4117-beed-6e3f7b8b8ca9
# ╠═c6dfdffe-8dd7-4264-9b75-c435c5bbf941
# ╠═3b475ddd-be05-4c56-9b28-68a808fc6e11
# ╟─e243649b-b920-4ca3-b2f3-6e9b5ada13c9
# ╟─7d6bf89c-4a52-4ed3-93ba-08c9f972c7a4
# ╟─52c7978a-c51b-40ac-9604-0485ff469141
# ╟─bf5df253-2d64-470b-8592-e93a6bcd144a
# ╟─eb75c9bd-d3f1-4cd2-bcf1-b53e6f7bed96
# ╟─1fa31f4b-7ed5-46fa-87ad-e5a4d22d59d6
# ╟─d130ca1e-94be-48b3-9c09-956a7a6b6bf4
# ╟─e9e28b59-36a2-406c-8f1e-488140aa9bc8
# ╟─9aad3160-fb56-4407-bdb7-f969d2b982a3
# ╟─54e44992-423e-4ebb-92e6-2af89b52e7f7
# ╟─bb55121f-9e67-446d-bf4f-4fc3dfe48062
# ╠═3280488d-efef-4833-ae37-6ea534f50df4
# ╟─facb5dae-3ee9-4380-8c92-0e94c93c84bc
# ╟─14ef768c-7039-4f34-862d-f58acf89e7d6
# ╟─0b00c857-aeb8-47ee-a9c2-b94fc32e9fb3
# ╟─9b739a11-d8db-4ac5-8ca0-3c564f171431
# ╟─26c7cb69-1f1d-4d53-a8b9-62b25619f440
# ╟─132a1594-326c-4d48-88ce-b7756656b606
# ╟─c0418e2e-a6b6-4af5-a639-6d13952c88de
# ╟─7e1bcb20-a71a-4e9b-b797-dea6922f4cf8
# ╟─edeab52f-317e-42dc-840e-5bedece45dd8
# ╟─8c2bdb7c-aad4-4dd7-b6e2-97cf7dce0e56
# ╟─faaa4542-2066-49fc-b978-a6a45a4cca4e
# ╟─67918393-0efb-4c8a-a291-3d86f7853cce
# ╟─fd446c33-d439-439f-bd0a-f36770856cd2
# ╟─67ec5900-5ab4-4b8d-b9ac-7d34a01a7229
# ╟─4349710e-529b-4036-8986-6140292457c2
# ╟─9c73d7b0-547a-4577-8655-45a4e13df7a8
# ╟─7dfbac39-8e1b-4d88-830f-d18d94ed5e1b
# ╟─9ddf624d-1e9f-41d9-9dd3-743a2730e89a
# ╟─a842e84c-2566-4ef2-8801-2dcd489e2f37
# ╟─2b112f46-d59a-42aa-b214-4dc6112a4515
# ╟─6f8071a9-ddce-4e13-8814-b65c2d3f94d4
# ╟─32dccd18-3140-446d-b997-8fd01d0dd359
# ╟─03e2f580-43e2-48d7-8665-670e413af7cf
# ╟─77536c35-1f4a-4e39-b11c-96e99b273f0d
# ╟─f95b7574-f7d9-44d6-b4c1-bedefbcaad60
# ╟─f7572427-cff3-4292-9fa8-778cad219c27
# ╟─76c60a39-9d68-4765-b698-7c1943572be8
# ╟─5cfef29e-4687-46b2-89d0-97c7579e198e
# ╟─c8f1e2f2-cefb-4009-8c08-2574e1e6846a
# ╟─6aea3077-0fd9-47ab-8da6-30ef3fc46bda
# ╠═46a3593e-9653-49e8-8f11-b39b61176897
# ╠═4ecd7d82-d6ae-46ef-8e4a-1be8d34d3647
# ╠═a2db8dc8-4456-4dd6-b8b0-31794b7499ee
# ╠═db4e9ff8-1bb2-4291-9587-9d7a85a5beba
# ╠═ff1f8d8d-e33b-4b44-8beb-c1ea4e732d26
# ╠═106d13d1-5310-4a9f-a688-778351c56a9f
# ╠═342c4189-1164-4c0f-a4c9-029c8720caea
# ╠═8e492f7d-b959-4635-b524-feb48ba5f139
# ╟─c082ea74-39b4-4dab-92b0-35aed2cabd86
# ╟─ac89f674-57a1-4560-9c18-e42f502e0c5a
# ╟─d41acb72-8074-4b87-bafc-b63ef63832d9
# ╟─1c0d98f3-8766-4f43-ae3e-fc34bb09513e
# ╟─6409fa6d-2b63-49ea-9919-0e180c1e0f53
# ╟─28e66036-07a9-4247-9a57-c7810abc51b2
# ╟─5330dc7f-ca9b-4368-bab9-55e1a7ddd146
# ╟─56fd52ba-3733-47c7-9f13-933e175fddda
# ╟─06e18f3d-12d9-441a-b2ad-e689dbf5d859
# ╟─31a34e25-646f-45b0-a428-ae775ecb824e
# ╟─97f4d664-ba51-4e89-94dc-c9ac83128046
# ╟─9b0d584f-804c-4d58-99b3-9a5fb5d12e10
# ╠═d243e841-bfc0-4515-8c48-8c242d7073f5
# ╠═b32e7bc6-3d8f-42a1-8cac-809678a0ce9f
# ╠═9b6c17b6-a980-4ba2-9a96-c2da7e4ee1ec
# ╠═e98a4213-f05f-42c1-a3d1-612cce22abad
# ╠═192ceeef-d5c5-4786-9153-9151727de8df
# ╠═88d63216-f8dc-454f-be8c-874119538d69
# ╠═07adaccb-38d3-4d71-843f-f2ab2d34f5c8
# ╠═cd33ce99-d605-47eb-ac16-3852bccc9631
# ╠═8d10abd9-6122-442e-9132-bad68c149c2c
# ╠═e7728d14-43bc-4c9e-b64f-69f5e0dcea55
# ╠═28bc39bc-44be-464e-8ed1-da420e269103
# ╠═9d616ba5-1624-4fd7-a114-e63448fdc302
# ╠═a57f5e3c-94f1-489c-a09a-2511384a0eea
# ╟─deddfeed-dac1-47dd-a2aa-67b16156905f
# ╠═848476a4-56e2-459a-bb01-b198e28f2357
# ╠═3dac3b72-e4b4-4157-a4fc-a85044d35ace
# ╠═c71242fc-c32f-43b9-a8ed-7de061cb047d
# ╠═57a3aa69-1df4-449d-a37b-2a8699326dea
# ╠═06144962-023f-4549-80c2-cabeeb1e5da3
# ╠═d9139b78-7506-491c-aa50-e34824647856
# ╠═9d197f9f-fcca-4eb0-a0a1-1898bdccbd17
# ╠═9d880f01-6b60-4ba8-9de6-bbe9af3fd5ed
# ╠═f3c59944-835a-4c4d-a341-54c6cacbba70
