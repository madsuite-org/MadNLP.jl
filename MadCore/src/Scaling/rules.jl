#=
    NLP scaling rules: how to choose the factors (σ, Dx, Dc) of the scaled problem

        min  σ f(Dx x̃)   s.t.  Dc lcon ≤ Dc c(Dx x̃) ≤ Dc ucon,   lvar ./ Dx ≤ x̃ ≤ uvar ./ Dx

    A rule only computes the factors, in `compute_scaling!`. The callbacks apply them.
=#

"""
    AbstractNLPScaling

Rule that chooses the scaling of the objective (`σ`), of the variables (`Dx`, for the change
of variables `x = Dx x̃`) and of the constraints (`Dc`). The callbacks apply the factors, see
[`set_scaling!`](@ref).

A new rule implements [`compute_scaling!`](@ref), and may change [`needs_derivatives`](@ref) and
[`scales_before_push`](@ref).

Available rules: [`NoScaling`](@ref), [`GradientScaling`](@ref), [`EquilibrationScaling`](@ref)
and [`UserScaling`](@ref).
"""
abstract type AbstractNLPScaling end

"""
    ScalingData

What a rule knows of the problem, for the variables seen by the solver (without those removed
by [`MakeParameter`](@ref)):
- `x`: the point where the derivatives are evaluated;
- `lvar`, `uvar`: the bounds of the variables;
- `grad`: the gradient of the objective at `x`, or `nothing`;
- `jac`: the Jacobian at `x`, a `SparseMatrixCOO` or a dense matrix, or `nothing`;
- `nvar`: the number of variables of the original model;
- `free`: the indices of the variables of the solver in the original model.

`grad` and `jac` are `nothing` for a rule whose [`needs_derivatives`](@ref) is `false`.
"""
struct ScalingData{VX, VB, VG, MJ, VF}
    x::VX
    lvar::VB
    uvar::VB
    grad::VG
    jac::MJ
    nvar::Int
    free::VF
end

"""
    needs_derivatives(rule::AbstractNLPScaling)

Whether `rule` uses the gradient and the Jacobian; they are not evaluated otherwise.
"""
needs_derivatives(::AbstractNLPScaling) = true

"""
    scales_before_push(rule::AbstractNLPScaling)

Whether the starting point is pushed inside its bounds after the scaling, in the units of the
scaled problem (`true`, the default), or before it, in the original units (`false`). It also sets
the point where the derivatives are evaluated: the starting point projected onto the bounds, or
the pushed point. `false` for [`GradientScaling`](@ref), the order MadNLP has always used, and for
[`NoScaling`](@ref), for which the two are the same.
"""
scales_before_push(::AbstractNLPScaling) = true

"""
    compute_scaling!(rule::AbstractNLPScaling, con_scale, var_scale, data::ScalingData)

Store in `con_scale` and `var_scale` the factors `Dc` and `Dx` chosen by `rule`, and return the
factor `σ` of the objective. The two vectors are filled with ones on entry: a rule that does
not scale the variables leaves `var_scale` as it is. The factors must be positive and finite.
"""
function compute_scaling! end

"""
    NoScaling()

Keep the problem as it is.
"""
struct NoScaling <: AbstractNLPScaling end
needs_derivatives(::NoScaling) = false
scales_before_push(::NoScaling) = false
compute_scaling!(::NoScaling, con_scale::AbstractVector{T}, var_scale, data::ScalingData) where {T} = one(T)

"""
    GradientScaling(; max_gradient = 100, obj_target_gradient = 0, constr_target_gradient = 0, min_value = 1e-8)

Ipopt's `gradient-based` scaling. The factor of the objective and of each constraint is the
[`nlp_scale_factor`](@ref) of the infinity norm of its gradient. The variables are not scaled.
"""
struct GradientScaling{T <: Real} <: AbstractNLPScaling
    max_gradient::T
    obj_target_gradient::T
    constr_target_gradient::T
    min_value::T
end
GradientScaling(; max_gradient = 100.0, obj_target_gradient = 0.0, constr_target_gradient = 0.0, min_value = 1.0e-8) =
    GradientScaling(promote(max_gradient, obj_target_gradient, constr_target_gradient, min_value)...)

scales_before_push(::GradientScaling) = false

function compute_scaling!(rule::GradientScaling, con_scale::AbstractVector, var_scale, data::ScalingData)
    _set_con_scale!(con_scale, data.jac, rule.max_gradient; target_gradient = rule.constr_target_gradient, min_value = rule.min_value)
    return nlp_scale_factor(norm(data.grad, Inf), rule.max_gradient, rule.obj_target_gradient, rule.min_value)
end
_set_con_scale!(con_scale, jac::SparseMatrixCOO, max_gradient; kw...) = set_con_scale_sparse!(con_scale, jac.I, jac.V, max_gradient; kw...)
_set_con_scale!(con_scale, jac::AbstractMatrix, max_gradient; kw...) = set_con_scale_dense!(con_scale, jac, max_gradient; kw...)

"""
    EquilibrationScaling(; method = :ruiz, var_scaling = true, row_scaling = :down, kwargs...)

Scaling from the equilibration of the Jacobian, on the host, in five steps.

1. `Dx` comes from [`equilibration_factors`](@ref) (with `method`, `max_iter = 20` and
   `tol = 1e-3`). A variable that appears in no constraint gets `1 / |∂f/∂xⱼ|` when this is
   finite and nonzero; failing that, `1 / max(|lⱼ|, |uⱼ|)` when both bounds are finite and one
   is nonzero; failing that, 1. `Dx` is then clamped to `[var_min, var_max]`, by default
   `[1e-4, 1e4]`. With `var_scaling = false`, `Dx = 1`.
2. `Dc` scales each row of `J Dx` to the ∞-norm `con_target = 1`:
   - with `row_scaling = :down`, the default for `method = :ruiz`, the factor is
     `min(1, con_target / ‖row‖∞)`, which only scales a row down;
   - with `row_scaling = :two_sided`, the default for the other methods, the factor is
     `con_target / ‖row‖∞`, which may scale a row up or down. The factor is huge for a row whose
     gradient almost vanishes at the initial point, such as `x₁² + x₂²` close to 0.

   The factors are at least `min_value = 1e-8`. A row whose norm is zero or not finite is not
   scaled (see [`nlp_scale_factor`](@ref)).
3. `σ` scales `Dx ∇f` by the rule of [`GradientScaling`](@ref), with `obj_max_gradient = 100`,
   `obj_target_gradient = 0` and `min_value`.
4. A factor within `[1 / deadband, deadband]` is set to 1 (`deadband = 1` keeps them all):
   a problem that is already well scaled is left as it is.
5. With `pow2 = true` (the default), all the factors are rounded to powers of two, so that
   scaling and unscaling are exact.
"""
struct EquilibrationScaling <: AbstractNLPScaling
    method::Symbol
    max_iter::Int
    tol::Float64
    pow2::Bool
    var_scaling::Bool
    var_min::Float64
    var_max::Float64
    row_scaling::Symbol
    con_target::Float64
    obj_max_gradient::Float64
    obj_target_gradient::Float64
    min_value::Float64
    deadband::Float64
end
function EquilibrationScaling(;
        method = :ruiz, max_iter = 20, tol = 1.0e-3, pow2 = true, var_scaling = true, var_min = 1.0e-4, var_max = 1.0e4,
        row_scaling = method === :ruiz ? :down : :two_sided, con_target = 1.0, obj_max_gradient = 100.0, obj_target_gradient = 0.0,
        min_value = 1.0e-8, deadband = 1.0,
    )
    method in (:ruiz, :geomean, :geomean_ruiz) ||
        throw(ArgumentError("unknown equilibration method $method: use :ruiz, :geomean or :geomean_ruiz"))
    row_scaling in (:two_sided, :down) || throw(ArgumentError("unknown row_scaling $row_scaling: use :two_sided or :down"))
    deadband >= 1 || throw(ArgumentError("deadband must be at least 1"))
    0 < var_min <= var_max || throw(ArgumentError("var_min and var_max must satisfy 0 < var_min <= var_max"))
    return EquilibrationScaling(
        method, max_iter, tol, pow2, var_scaling, var_min, var_max, row_scaling, con_target,
        obj_max_gradient, obj_target_gradient, min_value, deadband,
    )
end

function compute_scaling!(rule::EquilibrationScaling, con_scale::AbstractVector, var_scale, data::ScalingData)
    m, n = size(data.jac)
    I, J, V = _coo_on_host(data.jac)
    Dx, Dc, sigma = _equilibration_scaling(rule, I, J, V, m, n, Array(data.grad), Array(data.lvar), Array(data.uvar))
    copyto!(var_scale, Dx)
    copyto!(con_scale, Dc)
    return sigma
end
_coo_on_host(A::SparseMatrixCOO) = Array(A.I), Array(A.J), Array(A.V)
function _coo_on_host(A::AbstractMatrix)
    m, n = size(A)
    return repeat(1:m, n), repeat(1:n; inner = m), vec(Array(A))
end

_deadband(f, band) = inv(band) <= f <= band ? one(f) : f

# The factors (Dx, Dc, σ) of `rule` for the m × n Jacobian (jrows, jcols, jvals), the gradient g and
# the bounds of the variables, all on the host.
function _equilibration_scaling(
        rule::EquilibrationScaling, jrows, jcols, jvals::AbstractVector{T}, m, n, g, lvar, uvar,
    ) where {T}
    (; min_value, con_target, pow2) = rule
    deadband = T(rule.deadband)

    # 1. Variable scaling
    Dx = ones(T, n)
    if rule.var_scaling
        _, Dx = equilibration_factors(jrows, jcols, jvals, m, n; rule.method, rule.max_iter, rule.tol, pow2 = false)
        in_jac = falses(n)
        for k in eachindex(jcols, jvals)
            v = jvals[k]
            (isfinite(v) && !iszero(v)) && (in_jac[jcols[k]] = true)
        end
        for j in 1:n
            in_jac[j] && continue
            gj, bj = abs(g[j]), max(abs(lvar[j]), abs(uvar[j]))
            Dx[j] = if isfinite(gj) && gj > 0
                inv(gj)
            elseif isfinite(bj) && bj > 0
                inv(bj)
            else
                one(T)
            end
        end
        Dx .= clamp.(Dx, T(rule.var_min), T(rule.var_max))
        Dx .= _deadband.(Dx, deadband)
        pow2 && (Dx .= _pow2.(Dx))
    end

    # 2. Row scaling of J Dx
    rnorm = zeros(T, m)
    for k in eachindex(jrows, jcols, jvals)
        i = jrows[k]
        rnorm[i] = max(rnorm[i], abs(jvals[k] * Dx[jcols[k]]))
    end
    target = rule.row_scaling === :two_sided ? con_target : 0.0
    Dc = _deadband.(nlp_scale_factor.(rnorm, con_target, target, min_value), deadband)
    pow2 && (Dc .= _pow2.(Dc))

    # 3. Objective scaling of Dx ∇f
    gnorm = maximum(abs, g .* Dx; init = zero(T))
    sigma = _deadband(nlp_scale_factor(gnorm, rule.obj_max_gradient, rule.obj_target_gradient, min_value), deadband)
    pow2 && (sigma = _pow2(sigma))

    return Dx, Dc, T(sigma)
end

"""
    UserScaling(; obj = 1, var = nothing, con = nothing)

Factors given by the user: `obj` for the objective, and the vectors `var` and `con` with one
factor per variable and per constraint of the original model (`nothing` for no scaling). As in
Ipopt's `user-scaling`, the factors multiply the functions; the variables are changed to
`x̃ = x ./ var`, so `var[j]` is the typical magnitude of the variable `j`.
"""
struct UserScaling{T <: Real, VX, VC} <: AbstractNLPScaling
    obj::T
    var::VX
    con::VC
    function UserScaling(; obj::T = 1.0, var::VX = nothing, con::VC = nothing) where {T <: Real, VX, VC}
        valid(d) = d === nothing || all(x -> isfinite(x) && x > 0, d)
        valid(obj) && valid(var) && valid(con) || throw(ArgumentError("the scaling factors must be positive and finite"))
        return new{T, VX, VC}(obj, var, con)
    end
end
needs_derivatives(::UserScaling) = false

function compute_scaling!(rule::UserScaling, con_scale::AbstractVector{T}, var_scale, data::ScalingData) where {T}
    if rule.con !== nothing
        length(rule.con) == length(con_scale) || throw(DimensionMismatch("con needs $(length(con_scale)) factors"))
        copyto!(con_scale, rule.con)
    end
    if rule.var !== nothing
        length(rule.var) == data.nvar || throw(DimensionMismatch("var needs $(data.nvar) factors"))
        var_full = copyto!(similar(var_scale, data.nvar), rule.var)
        var_scale .= view(var_full, data.free)
    end
    return T(rule.obj)
end
