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
    nlp_scaling_factors(nlp::AbstractNLPModel; kwargs...)

Return the factors `(Dx, Dc, σ)` of a [`ScaledNLPModel`](@ref) of `nlp` as host vectors and a
scalar. They are those of the rule [`EquilibrationScaling`](@ref) with the options `kwargs`,
for ∇f and J evaluated at the starting point of `nlp` projected onto its bounds.
"""
function nlp_scaling_factors(nlp::AbstractNLPModel; kwargs...)
    rule = EquilibrationScaling(; kwargs...)
    n, m = get_nvar(nlp), get_ncon(nlp)
    x0 = get_x0(nlp)

    # First-order data at the projected starting point, on the host. The return values of
    # the model's functions are not used: some models return `nothing`.
    lvar, uvar = Array(get_lvar(nlp)), Array(get_uvar(nlp))
    xhat = copyto!(similar(x0), clamp.(Array(x0), lvar, uvar))
    jrows, jcols = _jac_structure(nlp)
    jvals = similar(x0, length(jrows))
    isempty(jrows) || jac_coord!(nlp, xhat, jvals)
    g = similar(x0, n)
    grad!(nlp, xhat, g)
    return _equilibration_scaling(rule, jrows, jcols, Array(jvals), m, n, Array(g), lvar, uvar)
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
