#=
    ScaledNLPModel: a model seen through a change of variables and a scaling of its functions

        min  σ f(Dx x̃)   s.t.  Dc lcon ≤ Dc c(Dx x̃) ≤ Dc ucon,   lvar ./ Dx ≤ x̃ ≤ uvar ./ Dx

    with factors computed once, from the derivatives at the starting point projected onto the
    bounds. The model is evaluated at each call: only the factors are frozen.
=#

"""
    ScaledNLPModel(nlp::AbstractNLPModel, Dx, Dc, σ)
    ScaledNLPModel(nlp::AbstractNLPModel; kwargs...)

The model `nlp` after the change of variables `x = Dx x̃` and the scaling of its objective by
`σ > 0` and of its constraints by `Dc > 0`:

    min  σ f(Dx x̃)   s.t.  Dc lcon ≤ Dc c(Dx x̃) ≤ Dc ucon,   lvar ./ Dx ≤ x̃ ≤ uvar ./ Dx

The model is evaluated at each call, at `x = Dx x̃`; only the factors are fixed. The factors
are given, or computed by [`nlp_scaling_factors`](@ref) with the keyword arguments `kwargs`.

Use [`unscale_solution`](@ref) to map a solution of the scaled model back to `nlp`.
"""
struct ScaledNLPModel{T, VT <: AbstractVector{T}, M <: AbstractNLPModel{T, VT}} <: AbstractNLPModel{T, VT}
    meta::NLPModelMeta{T, VT}
    counters::NLPModels.Counters
    inner::M
    Dx::VT
    Dc::VT
    obj_scale::T
    jac_scale::VT  # Dc[rows] .* Dx[cols], per nonzero of J
    hess_scale::VT # Dx[rows] .* Dx[cols], per nonzero of the Hessian
    x::VT          # Dx .* x̃, the point at which the model is evaluated
    v::VT          # buffer of size n
    y::VT          # buffer of size m
end

# A bound divided or multiplied by a factor, leaving an infinite bound as it is
_scale_bound(op, bound, factor) = isfinite(bound) ? op(bound, factor) : bound

# The structure of J and of the Hessian, on the host
function _jac_structure(nlp)
    x0 = get_x0(nlp)
    nnzj = get_nnzj(nlp.meta)
    I, J = similar(x0, Int, nnzj), similar(x0, Int, nnzj)
    nnzj > 0 && jac_structure!(nlp, I, J)
    return Array(I), Array(J)
end
function _hess_structure(nlp)
    x0 = get_x0(nlp)
    nnzh = get_nnzh(nlp.meta)
    I, J = similar(x0, Int, nnzh), similar(x0, Int, nnzh)
    nnzh > 0 && hess_structure!(nlp, I, J)
    return Array(I), Array(J)
end

ScaledNLPModel(nlp::AbstractNLPModel; kwargs...) = ScaledNLPModel(nlp, nlp_scaling_factors(nlp; kwargs...)...)

function ScaledNLPModel(nlp::AbstractNLPModel{T, VT}, Dx::AbstractVector, Dc::AbstractVector, sigma::Real) where {T, VT}
    n, m = get_nvar(nlp), get_ncon(nlp)
    length(Dx) == n && length(Dc) == m || throw(DimensionMismatch("Dx needs $n factors and Dc $m"))
    all(>(0), Dx) && all(>(0), Dc) && sigma > 0 || throw(ArgumentError("the scaling factors must be positive"))
    x0 = get_x0(nlp)
    Dx_h, Dc_h = Array{T}(Array(Dx)), Array{T}(Array(Dc))
    jrows, jcols = _jac_structure(nlp)
    hrows, hcols = _hess_structure(nlp)

    # On the array type of the model
    to_vt(v) = copyto!(similar(x0, length(v)), v)
    Dx_d, Dc_d = to_vt(Dx_h), to_vt(Dc_h)
    jac_scale = to_vt(T[Dc_h[jrows[k]] * Dx_h[jcols[k]] for k in eachindex(jrows)])
    hess_scale = to_vt(T[Dx_h[hrows[k]] * Dx_h[hcols[k]] for k in eachindex(hrows)])

    meta = NLPModelMeta(
        n;
        ncon = m,
        nnzj = get_nnzj(nlp.meta),
        nnzh = get_nnzh(nlp.meta),
        x0 = x0 ./ Dx_d,
        y0 = T(sigma) .* get_y0(nlp) ./ Dc_d,
        lvar = _scale_bound.(/, get_lvar(nlp), Dx_d),
        uvar = _scale_bound.(/, get_uvar(nlp), Dx_d),
        lcon = _scale_bound.(*, get_lcon(nlp), Dc_d),
        ucon = _scale_bound.(*, get_ucon(nlp), Dc_d),
        lin = nlp.meta.lin,
        lin_nnzj = nlp.meta.lin_nnzj,
        nln_nnzj = nlp.meta.nln_nnzj,
        minimize = get_minimize(nlp),
        name = nlp.meta.name,
    )
    return ScaledNLPModel(
        meta, NLPModels.Counters(), nlp, Dx_d, Dc_d, T(sigma), jac_scale, hess_scale,
        similar(x0, n), similar(x0, n), similar(x0, m),
    )
end

"""
    nlp_scaling_factors(nlp::AbstractNLPModel; method = :ruiz, var_scaling = true, row_scaling = :two_sided, kwargs...)

Return the factors `(Dx, Dc, σ)` of a [`ScaledNLPModel`](@ref) of `nlp` as host vectors and a
scalar. They are computed from ∇f and J at `x̂`, the starting point of `nlp` projected onto
its bounds, in four steps.

1. `Dx` comes from the equilibration of `J(x̂)` ([`equilibration_factors`](@ref) with
   `method`, `max_iter`, `tol`). A variable that appears in no constraint gets
   `1 / |∂f/∂xⱼ(x̂)|` when this is finite and nonzero; failing that,
   `1 / max(|lⱼ|, |uⱼ|)` when both bounds are finite and one is nonzero; failing that, 1.
   `Dx` is then clamped to `[var_min, var_max]`. With `var_scaling = false`, `Dx = 1`.
2. `Dc` scales each row of `J(x̂) Dx` to the ∞-norm `con_target`:
   - with `row_scaling = :two_sided`, the factor is `con_target / ‖row‖∞`, which may scale
     a row up or down;
   - with `row_scaling = :down`, the factor is `min(1, con_target / ‖row‖∞)`, which only
     scales a row down.

   The factors are at least `min_value`. A row whose norm is zero or not finite is not
   scaled (see [`nlp_scale_factor`](@ref)).
3. `σ` scales `Dx ∇f(x̂)` by the rule of the gradient-based scaling, with `obj_max_gradient`,
   `obj_target_gradient` and `min_value` ([`nlp_scale_factor`](@ref)).
4. A factor within `[1 / deadband, deadband]` is set to 1 (`deadband = 1` keeps them all):
   a problem that is already well scaled is left as it is.
5. With `pow2 = true`, all the factors are rounded to powers of two, so that scaling and
   unscaling are exact.
"""
_deadband(f, band) = inv(band) <= f <= band ? one(f) : f

function nlp_scaling_factors(
    nlp::AbstractNLPModel{T, VT};
    method::Symbol = :ruiz,
    max_iter::Integer = 20,
    tol = 1e-3,
    pow2::Bool = true,
    var_scaling::Bool = true,
    var_min = 1e-4,
    var_max = 1e4,
    row_scaling::Symbol = :two_sided,
    con_target = 1.0,
    obj_max_gradient = 100.0,
    obj_target_gradient = 0.0,
    min_value = 1e-8,
    deadband = 1.0,
) where {T, VT}
    deadband >= 1 || throw(ArgumentError("deadband must be at least 1"))
    row_scaling in (:two_sided, :down) || throw(ArgumentError("unknown row_scaling $row_scaling: use :two_sided or :down"))
    n, m = get_nvar(nlp), get_ncon(nlp)
    x0 = get_x0(nlp)

    # First-order data at the projected starting point, on the host. The return values of
    # the model's functions are not used: some models return `nothing`.
    lvar, uvar = Array(get_lvar(nlp)), Array(get_uvar(nlp))
    xhat = copyto!(similar(x0), clamp.(Array(x0), lvar, uvar))
    jrows, jcols = _jac_structure(nlp)
    jvals_d = similar(x0, length(jrows))
    isempty(jrows) || jac_coord!(nlp, xhat, jvals_d)
    g_d = similar(x0, n)
    grad!(nlp, xhat, g_d)
    g, jvals = Array(g_d), Array(jvals_d)

    # 1. Variable scaling
    Dx = ones(T, n)
    if var_scaling
        _, Dx = equilibration_factors(jrows, jcols, jvals, m, n; method, max_iter, tol, pow2 = false)
        in_jac = falses(n)
        for k in eachindex(jcols)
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
        Dx .= clamp.(Dx, T(var_min), T(var_max))
        Dx .= _deadband.(Dx, T(deadband))
        pow2 && (Dx .= _pow2.(Dx))
    end

    # 2. Row scaling of J Dx
    rnorm = zeros(T, m)
    for k in eachindex(jvals)
        i = jrows[k]
        rnorm[i] = max(rnorm[i], abs(jvals[k] * Dx[jcols[k]]))
    end
    target = row_scaling === :two_sided ? con_target : zero(T)
    Dc = _deadband.(nlp_scale_factor.(rnorm, con_target, target, min_value), T(deadband))
    pow2 && (Dc .= _pow2.(Dc))

    # 3. Objective scaling of Dx ∇f
    gnorm = maximum(abs, g .* Dx; init = zero(T))
    sigma = _deadband(nlp_scale_factor(gnorm, obj_max_gradient, obj_target_gradient, min_value), T(deadband))
    pow2 && (sigma = _pow2(sigma))

    return Dx, Dc, T(sigma)
end

# the point of the original model
_unscaled_x!(m::ScaledNLPModel, x) = (m.x .= m.Dx .* x; m.x)

function NLPModels.obj(m::ScaledNLPModel, x::AbstractVector)
    return m.obj_scale * obj(m.inner, _unscaled_x!(m, x))
end

function NLPModels.grad!(m::ScaledNLPModel, x::AbstractVector, g::AbstractVector)
    grad!(m.inner, _unscaled_x!(m, x), g)
    g .*= m.obj_scale .* m.Dx
    return g
end

function NLPModels.cons!(m::ScaledNLPModel, x::AbstractVector, c::AbstractVector)
    cons!(m.inner, _unscaled_x!(m, x), c)
    c .*= m.Dc
    return c
end

NLPModels.jac_structure!(m::ScaledNLPModel, I::AbstractVector, J::AbstractVector) = jac_structure!(m.inner, I, J)
NLPModels.hess_structure!(m::ScaledNLPModel, I::AbstractVector, J::AbstractVector) = hess_structure!(m.inner, I, J)

function NLPModels.jac_coord!(m::ScaledNLPModel, x::AbstractVector, J::AbstractVector)
    jac_coord!(m.inner, _unscaled_x!(m, x), J)
    J .*= m.jac_scale
    return J
end

function NLPModels.jprod!(m::ScaledNLPModel, x::AbstractVector, v::AbstractVector, Jv::AbstractVector)
    m.v .= m.Dx .* v
    NLPModels.jprod!(m.inner, _unscaled_x!(m, x), m.v, Jv)
    Jv .*= m.Dc
    return Jv
end

function NLPModels.jtprod!(m::ScaledNLPModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector)
    m.y .= m.Dc .* v
    NLPModels.jtprod!(m.inner, _unscaled_x!(m, x), m.y, Jtv)
    Jtv .*= m.Dx
    return Jtv
end

function NLPModels.hess_coord!(
    m::ScaledNLPModel{T},
    x::AbstractVector,
    y::AbstractVector,
    H::AbstractVector;
    obj_weight = one(T),
) where {T}
    m.y .= m.Dc .* y
    hess_coord!(m.inner, _unscaled_x!(m, x), m.y, H; obj_weight = obj_weight * m.obj_scale)
    H .*= m.hess_scale
    return H
end

function NLPModels.hess_coord!(m::ScaledNLPModel{T}, x::AbstractVector, H::AbstractVector; obj_weight = one(T)) where {T}
    hess_coord!(m.inner, _unscaled_x!(m, x), H; obj_weight = obj_weight * m.obj_scale)
    H .*= m.hess_scale
    return H
end

function NLPModels.hprod!(
    m::ScaledNLPModel{T},
    x::AbstractVector,
    y::AbstractVector,
    v::AbstractVector,
    Hv::AbstractVector;
    obj_weight = one(T),
) where {T}
    m.y .= m.Dc .* y
    m.v .= m.Dx .* v
    NLPModels.hprod!(m.inner, _unscaled_x!(m, x), m.y, m.v, Hv; obj_weight = obj_weight * m.obj_scale)
    Hv .*= m.Dx
    return Hv
end

function NLPModels.jac_dense!(m::ScaledNLPModel, x::AbstractVector, J::AbstractMatrix)
    jac_dense!(m.inner, _unscaled_x!(m, x), J)
    J .*= m.Dc .* m.Dx'
    return J
end

function NLPModels.hess_dense!(
    m::ScaledNLPModel{T},
    x::AbstractVector,
    y::AbstractVector,
    H::AbstractMatrix;
    obj_weight = one(T),
) where {T}
    m.y .= m.Dc .* y
    hess_dense!(m.inner, _unscaled_x!(m, x), m.y, H; obj_weight = obj_weight * m.obj_scale)
    H .*= m.Dx .* m.Dx'
    return H
end

"""
    unscale_solution(m::ScaledNLPModel, stats::MadNLPExecutionStats)

The result for the original model `m.inner`, from the result `stats` of the scaled model `m`:
`x = Dx x̃`, `y = Dc ỹ / σ`, `z = z̃ ./ (σ Dx)`, the constraints `c̃ ./ Dc` and the objective
divided by `σ`. The infeasibilities are those of the original model at `x`:
`primal_feas` is the largest violation of the bounds of `c(x)` and `x`, and `dual_feas` is
`‖±∇f + Jᵀy - zˡ + zᵘ‖∞` (with the sign of the minimized objective). Computing `dual_feas`
evaluates the gradient and a Jacobian-transpose product of the original model.
"""
function unscale_solution(m::ScaledNLPModel{T}, stats::MadNLPExecutionStats) where {T}
    nlp = m.inner
    sigma = m.obj_scale
    x = stats.solution .* m.Dx
    y = stats.multipliers .* m.Dc ./ sigma
    zl = stats.multipliers_L ./ (sigma .* m.Dx)
    zu = stats.multipliers_U ./ (sigma .* m.Dx)
    cons = stats.constraints ./ m.Dc

    violation(v, l, u) = max(l - v, v - u, zero(v))
    primal_feas = max(
        mapreduce(violation, max, cons, get_lcon(nlp), get_ucon(nlp); init = zero(T)),
        mapreduce(violation, max, x, get_lvar(nlp), get_uvar(nlp); init = zero(T)),
    )
    # the return values of the model's functions are not used: some models return `nothing`
    r = similar(x)
    grad!(nlp, x, r)
    get_minimize(nlp) || (r .*= -one(T))
    if get_ncon(nlp) > 0
        jtv = similar(x)
        NLPModels.jtprod!(nlp, x, y, jtv)
        r .+= jtv
    end
    r .+= zu .- zl
    dual_feas = maximum(abs, r; init = zero(T))

    return MadNLPExecutionStats(
        stats.options,
        stats.status,
        x,
        stats.objective / sigma,
        cons,
        dual_feas,
        primal_feas,
        y,
        zl,
        zu,
        stats.iter,
        stats.counters,
    )
end
