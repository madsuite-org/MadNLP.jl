#=
    MadNLP wrappers

    MadNLP adapts any AbstractNLPModel to avoid numerical issues.
    The `AbstractNLPModel` is wrapped as a `SparseCallback` or as a `DenseCallback`
    (if both nlp.meta.sparse_jacobian and nlp.meta.sparse_hessian are set to false).

    The wrapper reformulates the model by:
    1. scaling the objective, the variables and the constraints.
    2. removing the fixed variables from the formulation.

    The scaling can be switched off by setting `nlp_scaling=false` in the options.

    Four cases can occur for the fixed variables:

    Case #1. The problem doesn't have any fixed variable
        MadNLP sets `fixed_variable_treatment=NoFixedVariables()`
        and falls back to the default callbacks (that just apply the scaling).

    Case #2. `fixed_variable_treatment=RelaxBound`
        MadNLP slightly relaxes the bounds of the fixed variables during
        the initialization. The wrapper falls back to the default callbacks, similarly as with Case #1.

    Case #3. `callback=DenseCallback` and `fixed_variable_treatment=MakeParameter`
        Reformulate the fixed variables as dummy variables that are kept
        at their bounds. The problem's dimension is not modified. The wrapper
        modifies the Jacobian by filling the fixed columns with 0,
        and the Hessian by filling the fixed columns and rows with 0 for
        the non-diagonal elements, 1 for the diagonal ones.

    Case #4. `callback=SparseCallback` and `fixed_variable_treatment=MakeParameter`
        Remove the fixed variables from the model. As a consequence, the problem's
        dimension is reduced after the reformulation.
=#

"""
    AbstractFixedVariableTreatment

Abstract type to define the reformulation of the fixed variables inside MadNLP.
"""
abstract type AbstractFixedVariableTreatment end

"""
    NoFixedVariables <: AbstractFixedVariableTreatment

Do nothing if the problem has no fixed variables.
"""
struct NoFixedVariables <: AbstractFixedVariableTreatment end

"""
    MakeParameter{T, VT, VI} <: AbstractFixedVariableTreatment

Remove the fixed variables from the optimization variables and
define them as problem's parameters.

"""
struct MakeParameter{T, VT <: AbstractVector{T}, VI} <: AbstractFixedVariableTreatment
    free::VI
    fixed::VI
    ind_jac_free::VI
    ind_hess_free::VI
    x_full::VT
    g_full::VT
end

"""
    RelaxBound <: AbstractFixedVariableTreatment

Relax the fixed variables ``x = x_{fixed}`` as bounded
variables ``x_{fixed} - ϵ ≤ x ≤ x_{fixed} + ϵ``, with
``ϵ`` a small-enough parameter.

"""
struct RelaxBound <: AbstractFixedVariableTreatment end

"""
    AbstractEqualityTreatment

Abstract type to define the reformulation of the equality
constraints inside MadNLP.
"""
abstract type AbstractEqualityTreatment end

"""
    EnforceEquality <: AbstractEqualityTreatment

Keep the equality constraints intact.

The solution returned by MadNLP will respect the equality constraints.
"""
struct EnforceEquality <: AbstractEqualityTreatment end

"""
    RelaxEquality <: AbstractEqualityTreatment

Relax the equality constraints ``g(x) = 0`` with two
inequality constraints, as ``-ϵ ≤ g(x) ≤ ϵ``. The parameter
``ϵ`` is usually small.

The solution returned by MadNLP will satisfy the equality
constraints only up to a tolerance ``ϵ``.

"""
struct RelaxEquality <: AbstractEqualityTreatment end

"""
    AbstractCallback{T, VT, FH}

Wrap the `AbstractNLPModel` passed by the user in a form amenable to MadNLP.

An `AbstractCallback` handles the scaling of the problem and the
reformulations of the equality constraints and fixed variables.

"""
abstract type AbstractCallback{T, VT, FH} end

"""
    create_callback(
        ::Type{Callback},
        nlp::AbstractNLPModel{T, VT};
        fixed_variable_treatment=MakeParameter,
        equality_treatment=EnforceEquality,
    ) where {T, VT}

Wrap the nonlinear program `nlp` using the callback wrapper
with type `Callback`. The option `fixed_variable_treatment`
decides if the fixed variables are relaxed (`RelaxBound`)
or removed (`MakeParameter`). The option `equality_treatment`
decides if the equality constraints are kept as is
(`EnforceEquality`) or relaxed (`RelaxEquality`).

The solver calls the positional form
`create_callback(Callback, nlp, fixed_variable_treatment, equality_treatment)`, which lets the
compiler infer the type of the callback it returns. A new callback type only needs to implement
the keyword form above: the positional form falls back to it.

"""
function create_callback end

"""
    SparseCallback{T, VT} <: AbstractCallback{T, VT}

Wrap an `AbstractNLPModel` using sparse structures.

"""
struct SparseCallback{
    T,
    VT<:AbstractVector{T},
    VI<:AbstractVector{Int},
    I<:AbstractNLPModel{T,VT},
    FH<:AbstractFixedVariableTreatment,
    EH<:AbstractEqualityTreatment,
} <: AbstractCallback{T,VT, FH}
    nlp::I
    nvar::Int
    ncon::Int
    nnzj::Int
    nnzh::Int

    con_buffer::VT
    jac_buffer::VT
    grad_buffer::VT
    hess_buffer::VT

    jac_I::VI
    jac_J::VI
    hess_I::VI
    hess_J::VI

    obj_scale::Base.RefValue{T}
    obj_sign::T
    con_scale::VT
    var_scale::VT # Dx, for the change of variables x = Dx x̃
    is_var_scaled::Base.RefValue{Bool} # false if var_scale is all ones
    x_buffer::VT # Dx x̃, the point where the model is evaluated
    jac_scale::VT # con_scale[jac_I] .* var_scale[jac_J]

    fixed_handler::FH
    equality_handler::EH

    ind_eq::VI
    ind_ineq::VI
    ind_fixed::VI
    ind_lb::VI
    ind_ub::VI
    ind_llb::VI
    ind_uub::VI
end

"""
    DenseCallback{T, VT} <: AbstractCallback{T, VT}

Wrap an `AbstractNLPModel` using dense structures.

"""
struct DenseCallback{
    T,
    VT<:AbstractVector{T},
    VI<:AbstractVector{Int},
    I<:AbstractNLPModel{T,VT},
    FH<:AbstractFixedVariableTreatment,
    EH<:AbstractEqualityTreatment,
} <: AbstractCallback{T,VT, FH}
    nlp::I
    nvar::Int
    ncon::Int

    con_buffer::VT
    grad_buffer::VT

    obj_scale::Base.RefValue{T}
    obj_sign::T
    con_scale::VT
    var_scale::VT # Dx, for the change of variables x = Dx x̃
    is_var_scaled::Base.RefValue{Bool} # false if var_scale is all ones
    x_buffer::VT # Dx x̃, the point where the model is evaluated

    fixed_handler::FH
    equality_handler::EH

    ind_eq::VI
    ind_ineq::VI
    ind_fixed::VI
    ind_lb::VI
    ind_ub::VI
    ind_llb::VI
    ind_uub::VI
end

"""
    create_array(cb::AbstractCallback, args...)

Allocate an uninitialized array of the same array type as the model's initial point.
`args` are passed to `similar`, e.g. `create_array(cb, Int32, n)`.
"""
create_array(cb::AbstractCallback, args...) = similar(get_x0(cb.nlp), args...)

#=
    Scaling
=#
"""
    nlp_scale_factor(gmax, max_gradient; target_gradient = 0, min_value = 1e-8)

Return the scaling factor of a function whose gradient has the infinity norm `gmax`, as in
Ipopt's `gradient-based` NLP scaling:
- with `target_gradient > 0`, the factor `target_gradient / gmax`, which may scale the function
  up (Ipopt's `nlp_scaling_obj_target_gradient` and `nlp_scaling_constr_target_gradient`);
- otherwise the factor `min(1, max_gradient / gmax)`, which only scales the function down.

The factor is at least `min_value` (Ipopt's `nlp_scaling_min_value`), so that a huge gradient at
the starting point does not make the function vanish from the scaled problem. A zero, infinite
or `NaN` norm says nothing of the scale of the function: the factor is then 1.
"""
@inline function nlp_scale_factor(
    gmax::T,
    max_gradient,
    target_gradient,
    min_value,
) where {T}
    (isfinite(gmax) && gmax > zero(T)) || return one(T)
    s = target_gradient > 0 ? T(target_gradient) / gmax : min(one(T), T(max_gradient) / gmax)
    return max(s, T(min_value))
end
nlp_scale_factor(gmax, max_gradient; target_gradient = 0, min_value = 1e-8) =
    nlp_scale_factor(gmax, max_gradient, target_gradient, min_value)

"""
    set_obj_scale!(obj_scale, f, max_gradient; target_gradient = 0, min_value = 1e-8)

Set `obj_scale[]` to the scaling factor [`nlp_scale_factor`](@ref) of the objective, whose
gradient is `f`: by default the scaled gradient has an infinity norm of at most
`max_gradient`, and the factor is at most 1.
"""
function set_obj_scale!(
    obj_scale,
    f::VT,
    max_gradient;
    target_gradient = 0,
    min_value = 1e-8,
) where {T,VT<:AbstractVector{T}}
    return obj_scale[] = nlp_scale_factor(norm(f, Inf), max_gradient, target_gradient, min_value)
end

"""
    set_con_scale_sparse!(con_scale, jac_I, jac_buffer, max_gradient; target_gradient = 0, min_value = 1e-8)

Set `con_scale` to the scaling factors [`nlp_scale_factor`](@ref) of the rows of the Jacobian,
stored in coordinate format with row indices `jac_I` and values `jac_buffer`: by default each
scaled row has an infinity norm of at most `max_gradient`, and the factors are at most 1.
"""
function set_con_scale_sparse!(
    con_scale::VT,
    jac_I,
    jac_buffer,
    max_gradient;
    target_gradient = 0,
    min_value = 1e-8,
) where {T,VT<:AbstractVector{T}}
    # the infinity norm of each row; an empty row keeps 0, and is not scaled
    fill!(con_scale, zero(T))
    update_con_scale_sparse!(con_scale, jac_I, jac_buffer)
    return map!(
        x -> nlp_scale_factor(x, max_gradient, target_gradient, min_value),
        con_scale,
        con_scale,
    )
end
function update_con_scale_sparse!(con_scale, jac_I, jac_buffer)
    @inbounds @simd for i in 1:length(jac_I)
        row = jac_I[i]
        con_scale[row] = max(con_scale[row], abs(jac_buffer[i]))
    end
end

"""
    set_jac_scale_sparse!(jac_scale, con_scale, jac_I)

Expand the row scaling `con_scale` to the nonzeros of the Jacobian.
"""
function set_jac_scale_sparse!(
    jac_scale::VT,
    con_scale,
    jac_I,
) where {T,VT<:AbstractVector{T}}
    return copyto!(jac_scale, @view(con_scale[jac_I]))
end

function set_con_scale_dense!(
    con_scale::VT,
    jac_buffer,
    max_gradient;
    target_gradient = 0,
    min_value = 1e-8,
) where {T,VT<:AbstractVector{T}}
    return con_scale .=
        nlp_scale_factor.(
            vec(mapreduce(abs, max, jac_buffer, dims = 2, init = zero(T))),
            max_gradient,
            target_gradient,
            min_value,
        )
end

"""
    create_sparse_fixed_handler(fixed_variable_treatment, nlp, jac_I, jac_J, hess_I, hess_J, hess_buffer)

Build the handler of the fixed variables used by [`SparseCallback`](@ref). Return the handler,
the number of variables, and the numbers of nonzeros of the Jacobian and the Hessian after
the treatment.
"""
function create_sparse_fixed_handler(
    fixed_variable_treatment::Type{MakeParameter},
    nlp,
    jac_I,
    jac_J,
    hess_I,
    hess_J,
    hess_buffer,
)
    n = get_nvar(nlp)
    lvar = get_lvar(nlp)
    uvar = get_uvar(nlp)
    nnzj = get_nnzj(nlp.meta)
    nnzh = get_nnzh(nlp.meta)

    isfixed = (lvar .== uvar)
    isfree = (lvar .< uvar)

    fixed = findall(isfixed)
    nfixed = length(fixed)

    if nfixed == 0
        return NoFixedVariables(), n, nnzj, nnzh
    end

    free = findall(isfree)
    nx = length(free)
    map_full_to_free = similar(jac_I, n) ; fill!(map_full_to_free, -1)
    map_full_to_free[free] .= 1:nx

    ind_jac_free = findall(@view(isfree[jac_J]))
    ind_hess_free = findall(@view(isfree[hess_I]) .&& @view(isfree[hess_J]))

    nnzh = length(ind_hess_free)
    Hi, Hj = similar(hess_I, nnzh), similar(hess_J, nnzh)
    copyto!(Hi, map_full_to_free[hess_I[ind_hess_free]])
    copyto!(Hj, map_full_to_free[hess_J[ind_hess_free]])
    resize!(hess_I, nnzh)
    resize!(hess_J, nnzh)
    copyto!(hess_I, Hi)
    copyto!(hess_J, Hj)

    nnzj = length(ind_jac_free)
    Ji, Jj = similar(jac_I, nnzj), similar(jac_J, nnzj)
    copyto!(Ji, jac_I[ind_jac_free])
    copyto!(Jj, map_full_to_free[jac_J[ind_jac_free]])
    resize!(jac_I, nnzj)
    resize!(jac_J, nnzj)
    copyto!(jac_I, Ji)
    copyto!(jac_J, Jj)

    x_full = copy(lvar)

    fixed_handler = MakeParameter(
        free,
        fixed,
        ind_jac_free,
        ind_hess_free,
        x_full,
        similar(lvar, n),
    )

    return fixed_handler, nx, nnzj, nnzh
end


function create_dense_fixed_handler(fixed_variable_treatment::Type{MakeParameter}, nlp)
    n = get_nvar(nlp)
    lvar = get_lvar(nlp)
    uvar = get_uvar(nlp)
    isfixed = (lvar .== uvar)
    fixed = findall(lvar .== uvar)
    if length(fixed) == 0
        return NoFixedVariables()
    else
        free = findall(lvar .< uvar)
        return MakeParameter(
            free,
            fixed,
            similar(fixed, 0),
            similar(fixed, 0),
            similar(lvar, 0),
            similar(lvar, n),
        )
    end
end

function create_sparse_fixed_handler(
    fixed_variable_treatment::Type{RelaxBound},
    nlp,
    jac_I,
    jac_J,
    hess_I,
    hess_J,
    hess_buffer,
)
    n = get_nvar(nlp)
    fixed_handler = RelaxBound()
    return fixed_handler, n, get_nnzj(nlp.meta), get_nnzh(nlp.meta)
end

function parse_indexes(lvar::AbstractVector{T}, uvar, lcon, ucon, equality_treatment) where {T}
    m = length(lcon)
    if m > 0
        if equality_treatment == EnforceEquality
            is_equality = lcon .== ucon
            ind_eq = findall(is_equality)
            ind_ineq = findall(~, is_equality)
        else
            ind_eq = similar(lvar, Int, 0)
            ind_ineq = similar(lvar, Int, m) .= 1:m
        end
        xl = [lvar; @inbounds(view(lcon, ind_ineq))]
        xu = [uvar; @inbounds(view(ucon, ind_ineq))]
    else
        ind_eq = similar(lvar, Int, 0)
        ind_ineq = similar(lvar, Int, 0)
        xl = lvar
        xu = uvar
    end

    is_upper_unbounded = uvar .== T(Inf)
    is_lower_unbounded = lvar .== -T(Inf)
    ind_llb = findall((.~is_lower_unbounded) .* is_upper_unbounded)
    ind_uub = findall((is_lower_unbounded) .* (.~is_upper_unbounded))
    ind_lb = findall(xl .!= -T(Inf))
    ind_ub = findall(xu .!= T(Inf))

    return (
        xl=xl,
        xu=xu,
        ind_eq=ind_eq,
        ind_ineq=ind_ineq,
        ind_lb=ind_lb,
        ind_ub=ind_ub,
        ind_llb=ind_llb,
        ind_uub=ind_uub,
    )
end

#=
    Constructors
=#

# Positional form, called by the solver. Types passed as keyword arguments are not inferred,
# so the treatments are passed positionally here. Callback types that implement only the
# keyword form fall back to it through this method.
create_callback(::Type{CB}, nlp::AbstractNLPModel, ::Type{FVT}, ::Type{EQT}) where {CB, FVT, EQT} =
    create_callback(CB, nlp; fixed_variable_treatment = FVT, equality_treatment = EQT)

function create_callback(
    ::Type{SparseCallback},
        nlp::AbstractNLPModel;
    fixed_variable_treatment = MakeParameter,
    equality_treatment = EnforceEquality,
    )
    return create_callback(SparseCallback, nlp, fixed_variable_treatment, equality_treatment)
end
function create_callback(
        ::Type{SparseCallback},
        nlp::AbstractNLPModel{T, VT},
        fixed_variable_treatment::Type{FVT},
        equality_treatment::Type{EQT},
    ) where {T, VT, FVT, EQT}
    n = get_nvar(nlp)
    m = get_ncon(nlp)
    nnzj = get_nnzj(nlp.meta)
    nnzh = get_nnzh(nlp.meta)

    x0 = get_x0(nlp)

    jac_I = similar(x0, Int, nnzj)
    jac_J = similar(x0, Int, nnzj)
    hess_I = similar(x0, Int, nnzh)
    hess_J = similar(x0, Int, nnzh)

    jac_buffer = similar(x0, nnzj)
    fill!(jac_buffer, zero(T))
    obj_scale = Ref(one(T))
    con_scale = similar(jac_buffer, m)
    fill!(con_scale, one(T))

    if nnzj > 0
        NLPModels.jac_structure!(nlp, jac_I, jac_J)
    end
    if nnzh > 0
        NLPModels.hess_structure!(nlp, hess_I, hess_J)
    end

    hess_buffer = similar(x0, nnzh)
    fill!(hess_buffer, zero(T))
    fixed_handler, nx, nnzj, nnzh = create_sparse_fixed_handler(
        fixed_variable_treatment,
        nlp,
        jac_I,
        jac_J,
        hess_I,
        hess_J,
        hess_buffer,
    )
    equality_handler = equality_treatment()

    jac_scale = similar(jac_buffer, nnzj)
    fill!(jac_scale, one(T))
    con_buffer = similar(x0, m)
    fill!(con_buffer, zero(T))
    grad_buffer = similar(x0, nx)
    fill!(grad_buffer, zero(T))

    # Get indexing
    lvar = get_lvar(nlp)
    uvar = get_uvar(nlp)
    lcon = get_lcon(nlp)
    ucon = get_ucon(nlp)

    # Get fixed variables
    ind_fixed = findall(lvar .== uvar)
    if length(ind_fixed) > 0 && fixed_variable_treatment == MakeParameter
        ind_free = findall(lvar .< uvar)
        # Remove fixed variables from problem's formulation
        lvar = lvar[ind_free]
        uvar = uvar[ind_free]
    end

    indexes = parse_indexes(lvar, uvar, lcon, ucon, equality_treatment)

    return SparseCallback(
        nlp,
        nx,
        m,
        nnzj,
        nnzh,
        con_buffer,
        jac_buffer,
        grad_buffer,
        hess_buffer,
        jac_I,
        jac_J,
        hess_I,
        hess_J,
        obj_scale,
        get_minimize(nlp) ? one(T) : -one(T),
        con_scale,
        fill!(similar(x0, nx), one(T)),
        Ref(false),
        similar(x0, nx),
        jac_scale,
        fixed_handler,
        equality_handler,
        indexes.ind_eq,
        indexes.ind_ineq,
        ind_fixed,
        indexes.ind_lb,
        indexes.ind_ub,
        indexes.ind_llb,
        indexes.ind_uub,
    )
end

function create_callback(
    ::Type{DenseCallback},
        nlp::AbstractNLPModel;
    fixed_variable_treatment = MakeParameter,
    equality_treatment = EnforceEquality,
    )
    return create_callback(DenseCallback, nlp, fixed_variable_treatment, equality_treatment)
end
function create_callback(
        ::Type{DenseCallback},
        nlp::AbstractNLPModel{T, VT},
        fixed_variable_treatment::Type{FVT},
        equality_treatment::Type{EQT},
    ) where {T, VT, FVT, EQT}
    n = get_nvar(nlp)
    m = get_ncon(nlp)

    x0 = similar(get_x0(nlp))
    con_buffer = similar(x0, m)
    fill!(con_buffer, zero(T))
    grad_buffer = similar(x0, n)
    fill!(grad_buffer, zero(T))
    obj_scale = Ref(one(T))
    con_scale = similar(x0, m)
    fill!(con_scale, one(T))

    fixed_handler = create_dense_fixed_handler(fixed_variable_treatment, nlp)
    equality_handler = equality_treatment()

    # Get indexing
    lvar = get_lvar(nlp)
    uvar = get_uvar(nlp)
    lcon = get_lcon(nlp)
    ucon = get_ucon(nlp)

    # Under MakeParameter the fixed variables are kept, but not their bounds
    kept_lvar, kept_uvar = _kept_bounds(fixed_handler, lvar, uvar)
    indexes = parse_indexes(kept_lvar, kept_uvar, lcon, ucon, equality_treatment)

    # Get fixed variables
    ind_fixed = findall(lvar .== uvar)

    return DenseCallback(
        nlp,
        n,
        m,
        con_buffer,
        grad_buffer,
        obj_scale,
        get_minimize(nlp) ? one(T) : -one(T),
        con_scale,
        fill!(similar(x0, n), one(T)),
        Ref(false),
        similar(x0, n),
        fixed_handler,
        equality_handler,
        indexes.ind_eq,
        indexes.ind_ineq,
        ind_fixed,
        indexes.ind_lb,
        indexes.ind_ub,
        indexes.ind_llb,
        indexes.ind_uub,
    )
end

_kept_bounds(fixed_handler::AbstractFixedVariableTreatment, lvar, uvar) = (lvar, uvar)
function _kept_bounds(fixed_handler::MakeParameter{<:Any, VT}, lvar, uvar) where {T, VT <: AbstractVector{T}}
    fixed = lvar .== uvar
    return ifelse.(fixed, -T(Inf), lvar), ifelse.(fixed, T(Inf), uvar)
end

#=
    Callback's initialization
=#

# Constant subtracted from each constraint. Under `RelaxEquality` every row is a
# slack row whose bounds carry the right-hand side, so the constant is zero and the
# relaxation is applied once, to the slack bounds.
function treat_equality_initialize!(::EnforceEquality, rhs, lcon, ucon)
    rhs .= (lcon .== ucon) .* lcon
    return
end
function treat_equality_initialize!(::RelaxEquality, rhs, lcon, ucon)
    fill!(rhs, zero(eltype(rhs)))
    return
end
# Initiate fixed variables. By default, do nothing.
function treat_fixed_variable_initialize!(cb::AbstractCallback, x0, lvar, uvar) end
function treat_fixed_variable_initialize!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x0,
    lvar,
    uvar,
)  where {T, VT, VI, NLP, FH<:MakeParameter}
    x0[cb.fixed_handler.fixed] .= lvar[cb.fixed_handler.fixed]
    lvar[cb.fixed_handler.fixed] .= -T(Inf)
    uvar[cb.fixed_handler.fixed] .=  T(Inf)
    return
end

"""
    initialize!(cb::AbstractCallback, x, xl, xu, y0, rhs, ind_ineq;
                scaling = NoScaling(), tol = 1e-8, bound_push = 1e-2, bound_fac = 1e-2)

Set the starting point `x`, its bounds `xl` and `xu`, the multipliers `y0` and the right-hand side
`rhs` from the model, scaled by the rule `scaling` ([`AbstractNLPScaling`](@ref)). The bounds are
relaxed by `tol`, and `x` is pushed inside them by `bound_push` and `bound_fac`, before or after the
scaling ([`scales_before_push`](@ref)).
"""
function initialize!(
    cb::AbstractCallback,
    x,
    xl,
    xu,
    y0,
    rhs,
    ind_ineq;
    scaling::AbstractNLPScaling = NoScaling(),
    tol = 1e-8,
    bound_push = 1e-2,
    bound_fac = 1e-2,
)
    x0 = variable(x)
    lvar = variable(xl)
    uvar = variable(xu)

    nlp = cb.nlp

    # Start from the original problem, also when the callback has been scaled before
    reset_scaling!(cb)
    x0 .= get_x0(cb)
    pack_y!(y0, cb, get_y0(cb))
    lvar .= get_lvar(cb)
    uvar .= get_uvar(cb)
    lcon = get_lcon(nlp)
    ucon = get_ucon(nlp)
    slack(xl) .= @inbounds(view(lcon, ind_ineq))
    slack(xu) .= @inbounds(view(ucon, ind_ineq))
    treat_equality_initialize!(cb.equality_handler, rhs, lcon, ucon)
    treat_fixed_variable_initialize!(cb, x0, lvar, uvar)

    if scales_before_push(scaling)
        x0 .= clamp.(x0, lvar, uvar)
        fill!(slack(x), zero(eltype(x0))) # set by the push, from the scaled constraints
        set_scaling!(cb, scaling, x, xl, xu, y0, rhs, ind_ineq)
        _relax_scaled_bounds!(cb, xl, xu, ind_ineq, tol)
        _push_start!(cb, x, xl, xu, ind_ineq, bound_push, bound_fac)
    else
        _relax_bounds!(xl, xu, tol)
        _push_start!(cb, x, xl, xu, ind_ineq, bound_push, bound_fac)
        scaling isa NoScaling || set_scaling!(cb, scaling, x, xl, xu, y0, rhs, ind_ineq)
    end
    return
end

function _relax_bounds!(xl, xu, tol)
    set_initial_bounds!(variable(xl), variable(xu), tol)
    set_initial_bounds!(slack(xl), slack(xu), tol)
    return
end

# Relax the bounds of the scaled problem, by the smaller of the relaxations `max(1, |b|) tol` in the
# units of the original problem and in those of the scaled problem. The first alone is large for a
# variable whose magnitude is far below one, and the second for one far above.
function _relax_scaled_bounds!(cb, xl, xu, ind_ineq, tol)
    tol > 0 || return
    lower(b, unit) = isfinite(b) ? b - max(min(one(b), unit), abs(b)) * tol : b
    upper(b, unit) = isfinite(b) ? b + max(min(one(b), unit), abs(b)) * tol : b
    # one original unit, in scaled units
    con_unit = @inbounds(view(cb.con_scale, ind_ineq))
    variable(xl) .= lower.(variable(xl), inv.(_var_scale(cb)))
    variable(xu) .= upper.(variable(xu), inv.(_var_scale(cb)))
    slack(xl) .= lower.(slack(xl), con_unit)
    slack(xu) .= upper.(slack(xu), con_unit)
    return
end

# Push the variables inside their bounds, then set the slacks to the constraints and push them.
function _push_start!(cb, x, xl, xu, ind_ineq, bound_push, bound_fac)
    initialize_variables!(variable(x), variable(xl), variable(xu), bound_push, bound_fac)
    eval_cons_callback!(cb, variable(x), cb.con_buffer)
    copyto!(slack(x), @inbounds(view(cb.con_buffer, ind_ineq)))
    initialize_variables!(slack(x), slack(xl), slack(xu), bound_push, bound_fac)
    return
end

#=
    Getters
=#

"""
    n_variables(cb::AbstractCallback)

Return the number of variables seen by the solver. This excludes the variables removed
by [`MakeParameter`](@ref).
"""
n_variables(cb::AbstractCallback) = get_nvar(cb.nlp)
"""
    n_constraints(cb::AbstractCallback)

Return the number of constraints of the model.
"""
n_constraints(cb::AbstractCallback) = get_ncon(cb.nlp)
get_x0(cb::AbstractCallback) = get_x0(cb.nlp)
get_y0(cb::AbstractCallback) = get_y0(cb.nlp)
get_lvar(cb::AbstractCallback) = get_lvar(cb.nlp)
get_uvar(cb::AbstractCallback) = get_uvar(cb.nlp)
# Getters to unpack solution
unpack_obj(cb::AbstractCallback, obj_val) = cb.obj_sign * obj_val ./ cb.obj_scale[]
"""
    unpack_cons!(c_full, cb::AbstractCallback, c)

Store in `c_full` the constraints `c` without the scaling of `cb`.
"""
function unpack_cons!(c_full::AbstractVector, cb::AbstractCallback, c::AbstractVector)
    c_full .= c ./ cb.con_scale
end
"""
    unpack_x!(x_full, cb::AbstractCallback, x)

Store in `x_full` the primal solution `x` in the variables of the original model.
"""
function unpack_x!(x_full, cb::AbstractCallback, x)
    x_full .= x .* _var_scale(cb)
end
"""
    unpack_z!(z_full, cb::AbstractCallback, z)

Store in `z_full` the bound multipliers `z` in the sign and scale of the original model.
"""
function unpack_z!(z_full, cb::AbstractCallback, z)
    z_full .= z .* (cb.obj_sign / cb.obj_scale[]) ./ _var_scale(cb)
end
"""
    unpack_y!(y_full, cb::AbstractCallback, y)

Store in `y_full` the constraint multipliers `y` in the sign and scale of the original model.
"""
function unpack_y!(y_full, cb::AbstractCallback, y)
    y_full .= (y .* cb.con_scale) .* (cb.obj_sign / cb.obj_scale[])
end

function pack_cons!(c, cb::AbstractCallback, c_full)
    return c .= c_full .* cb.con_scale
end
function pack_x!(x, cb::AbstractCallback, x_full)
    return _set_fixed_values!(cb.fixed_handler, x .= x_full ./ _var_scale(cb), get_lvar(cb.nlp))
end
function pack_z!(z, cb::AbstractCallback, z_full)
    return z .= z_full .* (cb.obj_scale[] * cb.obj_sign) .* _var_scale(cb)
end
function pack_y!(y, cb::AbstractCallback, y_full)
    return y .= y_full .* (cb.obj_scale[] * cb.obj_sign) ./ cb.con_scale
end
_set_fixed_values!(fixed_handler::AbstractFixedVariableTreatment, x, lvar) = x
_set_fixed_values!(fixed_handler::MakeParameter, x, lvar) = (x[fixed_handler.fixed] .= view(lvar, fixed_handler.fixed); x)

# N.B.: Special getters if we use SparseCallback with a MakeParameter fixed_handler,
# as the dimension of the problem is reduced.
function n_variables(cb::SparseCallback{T, VT, VI, NLP, FH}) where {T, VT, VI, NLP, FH<:MakeParameter}
    return length(cb.fixed_handler.free)
end
function get_x0(cb::SparseCallback{T, VT, VI, NLP, FH}) where {T, VT, VI, NLP, FH<:MakeParameter}
    free = cb.fixed_handler.free
    x0 = get_x0(cb.nlp)
    return x0[free]
end
function get_lvar(cb::SparseCallback{T, VT, VI, NLP, FH}) where {T, VT, VI, NLP, FH<:MakeParameter}
    free = cb.fixed_handler.free
    xl = get_lvar(cb.nlp)
    return xl[free]
end
function get_uvar(cb::SparseCallback{T, VT, VI, NLP, FH}) where {T, VT, VI, NLP, FH<:MakeParameter}
    free = cb.fixed_handler.free
    xu = get_uvar(cb.nlp)
    return xu[free]
end
function unpack_x!(x_full, cb::SparseCallback{T, VT, VI, NLP, FH}, x) where {T, VT, VI, NLP, FH<:MakeParameter}
    update_x!(cb, x)
    x_full .= cb.fixed_handler.x_full
end
function unpack_z!(z_full, cb::SparseCallback{T, VT, VI, NLP, FH}, z) where {T, VT, VI, NLP, FH<:MakeParameter}
    free = cb.fixed_handler.free
    z_full[free] .= z .* (cb.obj_sign / cb.obj_scale[]) ./ cb.var_scale
end
function pack_x!(x, cb::SparseCallback{T, VT, VI, NLP, FH}, x_full) where {T, VT, VI, NLP, FH <: MakeParameter}
    return x .= view(x_full, cb.fixed_handler.free) ./ cb.var_scale
end
function pack_z!(z, cb::SparseCallback{T, VT, VI, NLP, FH}, z_full) where {T, VT, VI, NLP, FH <: MakeParameter}
    return z .= view(z_full, cb.fixed_handler.free) .* (cb.obj_scale[] * cb.obj_sign) .* cb.var_scale
end


# Scale a bound, leaving an infinite bound as it is: `Inf * scale` has a `NaN` derivative
# when the scale is a dual number (`Inf * 0`).
_scale_bound(bound, scale) = isfinite(bound) ? bound * scale : bound

"""
    set_scaling!(cb::AbstractCallback, rule::AbstractNLPScaling, x, xl, xu, y, rhs, ind_ineq)

Compute the scaling of the problem with [`rule`](@ref AbstractNLPScaling), store it in `cb` and
apply it to the point `x`, the bounds `xl` and `xu`, the multipliers `y` and the right-hand side
`rhs`, which are those of the original problem on entry, as `initialize!` sets them. The
derivatives used by the rule are evaluated at `x`.

    set_scaling!(cb, x, xl, xu, y, rhs, ind_ineq, nlp_scaling_max_gradient;
                 min_value = 1e-8, obj_target_gradient = 0, constr_target_gradient = 0)

The same with the rule [`GradientScaling`](@ref).
"""
function set_scaling!(
        cb::Union{SparseCallback, DenseCallback}, rule::AbstractNLPScaling,
        x, xl, xu, y0, rhs, ind_ineq,
    )
    reset_scaling!(cb)
    data = _scaling_data(cb, rule, variable(x))
    cb.obj_scale[] = compute_scaling!(rule, cb.con_scale, cb.var_scale, data)
    _update_scaling!(cb)

    con_scale_slk = @inbounds(view(cb.con_scale, ind_ineq))
    y0 .*= cb.obj_scale[] ./ cb.con_scale
    pack_cons!(rhs, cb, rhs)
    slack(x) .*= con_scale_slk
    slack(xl) .= _scale_bound.(slack(xl), con_scale_slk)
    slack(xu) .= _scale_bound.(slack(xu), con_scale_slk)
    if cb.is_var_scaled[]
        variable(x) ./= cb.var_scale
        variable(xl) .= _scale_bound.(/, variable(xl), cb.var_scale)
        variable(xu) .= _scale_bound.(/, variable(xu), cb.var_scale)
    end
    return
end

function set_scaling!(
        cb::Union{SparseCallback, DenseCallback},
        x, xl, xu, y0, rhs, ind_ineq, nlp_scaling_max_gradient;
        min_value = 1.0e-8, obj_target_gradient = 0, constr_target_gradient = 0,
    )
    rule = GradientScaling(; max_gradient = nlp_scaling_max_gradient, obj_target_gradient, constr_target_gradient, min_value)
    return set_scaling!(cb, rule, x, xl, xu, y0, rhs, ind_ineq)
end

"""
    reset_scaling!(cb::AbstractCallback)

Set all the scaling factors of `cb` to one.
"""
reset_scaling!(cb::AbstractCallback) = cb
function reset_scaling!(cb::Union{SparseCallback{T}, DenseCallback{T}}) where {T}
    cb.obj_scale[] = one(T)
    fill!(cb.con_scale, one(T))
    fill!(cb.var_scale, one(T))
    cb.is_var_scaled[] = false
    _set_jac_scale!(cb)
    return cb
end

# Update what derives from the factors, once they are set
function _update_scaling!(cb::Union{SparseCallback{T}, DenseCallback{T}}) where {T}
    _unscale_fixed!(cb, cb.fixed_handler)
    cb.is_var_scaled[] = !all(isone, cb.var_scale)
    _set_jac_scale!(cb)
    return cb
end
# DenseCallback keeps the fixed variables under MakeParameter: they are not scaled
_unscale_fixed!(cb, fixed_handler) = cb
_unscale_fixed!(cb::DenseCallback, fixed_handler::MakeParameter) = (fill!(view(cb.var_scale, fixed_handler.fixed), one(eltype(cb.var_scale))); cb)

_set_jac_scale!(cb::DenseCallback) = cb
function _set_jac_scale!(cb::SparseCallback)
    set_jac_scale_sparse!(cb.jac_scale, cb.con_scale, cb.jac_I)
    cb.is_var_scaled[] && (cb.jac_scale .*= @inbounds(view(cb.var_scale, cb.jac_J)))
    return cb
end

# The data of a rule at `x`, for a callback without scaling
function _scaling_data(cb::AbstractCallback, rule::AbstractNLPScaling, x)
    grad, jac = needs_derivatives(rule) ? _scaling_derivatives(cb, x) : (nothing, nothing)
    return ScalingData(x, get_lvar(cb), get_uvar(cb), grad, jac, get_nvar(cb.nlp), _free_variables(cb))
end
_free_variables(cb::AbstractCallback) = Colon()
_free_variables(cb::SparseCallback{T, VT, VI, NLP, FH}) where {T, VT, VI, NLP, FH <: MakeParameter} = cb.fixed_handler.free

function _scaling_derivatives(cb::SparseCallback, x)
    # N.B.: Allocate the Jacobian here as it is used only once.
    jac = similar(cb.con_buffer, cb.nnzj)
    eval_jac_callback!(cb, x, jac)
    eval_grad_f_callback!(cb, x, cb.grad_buffer)
    return cb.grad_buffer, SparseMatrixCOO(cb.ncon, cb.nvar, cb.jac_I, cb.jac_J, jac)
end
function _scaling_derivatives(cb::DenseCallback, x)
    jac = similar(cb.grad_buffer, cb.ncon, cb.nvar)
    NLPModels.jac_dense!(cb.nlp, x, jac)
    _drop_fixed_columns!(cb.fixed_handler, jac)
    NLPModels.grad!(cb.nlp, x, cb.grad_buffer)
    _drop_fixed_columns!(cb.fixed_handler, cb.grad_buffer)
    return cb.grad_buffer, jac
end

# Under MakeParameter the fixed variables are kept but are not variables of the problem: the
# scaling leaves out their derivatives, as SparseCallback, which removes them, does.
_drop_fixed_columns!(fixed_handler::AbstractFixedVariableTreatment, A) = A
_drop_fixed_columns!(fixed_handler::MakeParameter, g::AbstractVector) = (fill!(view(g, fixed_handler.fixed), zero(eltype(g))); g)
_drop_fixed_columns!(fixed_handler::MakeParameter, J::AbstractMatrix) = (fill!(view(J, :, fixed_handler.fixed), zero(eltype(J))); J)

_is_var_scaled(cb::AbstractCallback) = false
_is_var_scaled(cb::Union{SparseCallback, DenseCallback}) = cb.is_var_scaled[]

# The scaling of the variables; one for a callback that has none (`true` is a neutral factor).
_var_scale(cb::AbstractCallback) = true
_var_scale(cb::Union{SparseCallback, DenseCallback}) = cb.var_scale

# The point of the original model at the point `x` of the solver: `x` itself, without a copy,
# when the variables are neither scaled nor removed.
_model_x(cb::AbstractCallback, x) = x
_model_x(cb::DenseCallback, x) = _scaled_x(cb, x)
_model_x(cb::SparseCallback, x) = _sparse_model_x(cb, cb.fixed_handler, x)
_sparse_model_x(cb, fixed_handler::AbstractFixedVariableTreatment, x) = _scaled_x(cb, x)
_sparse_model_x(cb, fixed_handler::MakeParameter, x) = (update_x!(cb, x); fixed_handler.x_full)
function _scaled_x(cb, x)
    cb.is_var_scaled[] || return x
    cb.x_buffer .= cb.var_scale .* x
    return cb.x_buffer
end

#=
    Callbacks: default
=#

"""
    eval_f_callback(cb::AbstractCallback, x)

Return the scaled objective at `x`. It does not count the evaluation or apply the sign of
the objective; [`eval_f_wrapper`](@ref) does.
"""
function eval_f_callback(cb::AbstractCallback, x::AbstractVector)
    return NLPModels.obj(cb.nlp, _model_x(cb, x)) * cb.obj_scale[]
end

"""
    eval_cons_callback!(cb::AbstractCallback, x, c)

Store in `c` the scaled constraints at `x`.
"""
function eval_cons_callback!(cb::AbstractCallback, x::AbstractVector, c::AbstractVector)
    NLPModels.cons!(cb.nlp, _model_x(cb, x), c)
    c .*= cb.con_scale
    return c
end

"""
    eval_grad_f_callback!(cb::AbstractCallback, x, grad)

Store in `grad` the scaled objective gradient at `x`.
"""
function eval_grad_f_callback!(
    cb::AbstractCallback{T},
    x::AbstractVector,
    grad::AbstractVector,
) where {T}
    NLPModels.grad!(cb.nlp, _model_x(cb, x), grad)
    grad .*= cb.obj_scale[] .* _var_scale(cb)
    return grad
end

function _eval_jtprod_wrapper!(
    cb::AbstractCallback,
    x::AbstractVector,
    v::AbstractVector,
    jvt::AbstractVector,
)
    y = cb.con_buffer
    y .= v .* cb.con_scale
    NLPModels.jtprod!(cb.nlp, _model_x(cb, x), y, jvt)
    jvt .*= _var_scale(cb)
    return jvt
end

#=
    Callbacks: SparseCallback
=#

"""
    jac_sparsity_callback!(cb::SparseCallback, I, J)

Store in `I` and `J` the row and column indices of the Jacobian.
"""
function jac_sparsity_callback!(cb::SparseCallback, I::AbstractVector, J::AbstractVector)
    copyto!(I, cb.jac_I)
    copyto!(J, cb.jac_J)
    return
end

"""
    hess_sparsity_callback!(cb::SparseCallback, I, J)

Store in `I` and `J` the row and column indices of the Hessian of the Lagrangian.
"""
function hess_sparsity_callback!(cb::SparseCallback, I::AbstractVector, J::AbstractVector)
    copyto!(I, cb.hess_I)
    copyto!(J, cb.hess_J)
    return
end

"""
    eval_jac_callback!(cb::AbstractCallback, x, jac)

Store in `jac` the scaled Jacobian at `x`: its nonzeros for a [`SparseCallback`](@ref), the
matrix for a [`DenseCallback`](@ref).
"""
function eval_jac_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    jac::AbstractVector,
) where {T, VT, VI, NLP, FH}
    NLPModels.jac_coord!(cb.nlp, _model_x(cb, x), jac)
    jac .*= cb.jac_scale
    return jac
end

function eval_jac_callback!(
    cb::SparseCallback{T},
    x::AbstractVector,
    jac::AbstractMatrix,
) where {T}
    jac_buffer = view(cb.jac_buffer, 1:cb.nnzj)
    eval_jac_callback!(cb, x, jac_buffer)
    fill!(jac, zero(T))
    @inbounds @simd for k in 1:length(cb.jac_I)
        i, j = cb.jac_I[k], cb.jac_J[k]
        jac[i, j] += jac_buffer[k]
    end
    return jac
end

"""
    eval_lag_hess_callback!(cb::AbstractCallback, x, y, hess; obj_weight = 1)

Store in `hess` the scaled Hessian of the Lagrangian at `(x, y)`: its nonzeros for a
[`SparseCallback`](@ref), the matrix for a [`DenseCallback`](@ref).
"""
function eval_lag_hess_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractVector;
    obj_weight = one(T),
) where {T, VT, VI, NLP, FH}
    cb.con_buffer .= y .* cb.con_scale
    nnzh_orig = get_nnzh(cb.nlp.meta)
    NLPModels.hess_coord!(
        cb.nlp,
        _model_x(cb, x),
        cb.con_buffer,
        view(hess, 1:nnzh_orig);
        obj_weight = obj_weight * cb.obj_scale[],
    )
    _scale_hess!(cb, view(hess, 1:nnzh_orig))
    return hess
end

# Scale the Hessian of the original model: Dx H Dx
function _scale_hess!(cb::SparseCallback, hess::AbstractVector)
    cb.is_var_scaled[] && (hess .*= @inbounds(view(cb.var_scale, cb.hess_I)) .* @inbounds(view(cb.var_scale, cb.hess_J)))
    return hess
end
function _scale_hess!(cb::DenseCallback, hess::AbstractMatrix)
    cb.is_var_scaled[] && (hess .*= cb.var_scale .* cb.var_scale')
    return hess
end

function eval_lag_hess_callback!(
    cb::SparseCallback{T},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractMatrix;
    obj_weight = one(T),
) where {T}
    hess_buffer = view(cb.hess_buffer, 1:cb.nnzh)
    # N.B.: the objective scaling is applied inside the vector callback
    eval_lag_hess_callback!(cb, x, y, hess_buffer; obj_weight = obj_weight)
    fill!(hess, zero(T))
    @inbounds @simd for k in 1:length(cb.hess_I)
        i, j = cb.hess_I[k], cb.hess_J[k]
        hess[i, j] += hess_buffer[k]
        if i != j
            hess[j, i] += hess_buffer[k]
        end
    end
    return hess
end

#=
    Callback: DenseCallback
=#

function eval_jac_callback!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    jac::AbstractMatrix,
) where {T, VT, VI, NLP, FH}
    NLPModels.jac_dense!(cb.nlp, _model_x(cb, x), jac)
    jac .*= cb.con_scale .* cb.var_scale'
    return jac
end

function eval_lag_hess_callback!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractMatrix;
    obj_weight = one(T),
) where {T, VT, VI, NLP, FH}
    cb.con_buffer .= y .* cb.con_scale
    NLPModels.hess_dense!(cb.nlp, _model_x(cb, x), cb.con_buffer, hess; obj_weight = obj_weight * cb.obj_scale[])
    _scale_hess!(cb, hess)
    return hess
end

#=
    Callback for SparseCallback+MakeParameter
=#

function update_x!(fixed_handler::MakeParameter, x::AbstractVector)
    # Always copy: comparing `x` with the last point costs as much as the copy.
    fixed_handler.x_full[fixed_handler.free] .= x
    return
end

# x_full[free] = Dx x: the point of the original model, with the fixed variables
function update_x!(cb::SparseCallback{T, VT, VI, NLP, FH}, x::AbstractVector) where {T, VT, VI, NLP, FH <: MakeParameter}
    cb.fixed_handler.x_full[cb.fixed_handler.free] .= cb.var_scale .* x
    return
end

function eval_f_callback(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    x_full = _model_x(cb, x)
    return NLPModels.obj(cb.nlp, x_full) * cb.obj_scale[]
end

function eval_cons_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    c::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    x_full = _model_x(cb, x)
    NLPModels.cons!(cb.nlp, x_full, c)
    c .*= cb.con_scale
    return c
end

function eval_grad_f_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    grad::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    x_full = _model_x(cb, x)
    g_full = cb.fixed_handler.g_full
    NLPModels.grad!(cb.nlp, x_full, g_full)
    grad .= g_full[cb.fixed_handler.free]
    grad .*= cb.obj_scale[] .* cb.var_scale
    return grad
end

function eval_jac_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    jac::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    nnzj_orig = get_nnzj(cb.nlp.meta)
    jac_full = cb.jac_buffer
    x_full = _model_x(cb, x)
    @assert length(jac_full) == nnzj_orig
    NLPModels.jac_coord!(cb.nlp, x_full, jac_full)
    jac .= @inbounds(view(jac_full, cb.fixed_handler.ind_jac_free))
    jac .*= cb.jac_scale
    return jac
end

function _eval_jtprod_wrapper!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    v::AbstractVector,
    jvt::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    x_full = _model_x(cb, x)
    jvt_full = cb.fixed_handler.g_full
    y = cb.con_buffer
    y .= v .* cb.con_scale
    NLPModels.jtprod!(cb.nlp, x_full, y, jvt_full)
    jvt .= jvt_full[cb.fixed_handler.free] .* cb.var_scale
    return jvt
end

function eval_lag_hess_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractVector;
    obj_weight = one(T),
) where {T, VT, VI, NLP, FH<:MakeParameter}
    x_full = _model_x(cb, x)
    nnzh_orig = get_nnzh(cb.nlp.meta)
    hess_full = cb.hess_buffer
    @assert length(hess_full) == nnzh_orig
    cb.con_buffer .= y .* cb.con_scale
    NLPModels.hess_coord!(
        cb.nlp,
        x_full,
        cb.con_buffer,
        hess_full;
        obj_weight = obj_weight * cb.obj_scale[],
    )
    hess .= @inbounds(view(hess_full, cb.fixed_handler.ind_hess_free))
    _scale_hess!(cb, hess)
    return hess
end

#=
    Callback for DenseCallback+MakeParameter
=#

function eval_grad_f_callback!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    grad::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    NLPModels.grad!(cb.nlp, _model_x(cb, x), grad)
    grad .*= cb.obj_scale[] .* _var_scale(cb)
    map!(
         (x, y) -> x - y,
        @inbounds(view(grad, cb.fixed_handler.fixed)),
        @inbounds(view(x, cb.fixed_handler.fixed)),
        @inbounds(view(get_lvar(cb.nlp), cb.fixed_handler.fixed))
    )
    return grad
end

function eval_jac_callback!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    jac::AbstractMatrix,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    NLPModels.jac_dense!(cb.nlp, _model_x(cb, x), jac)
    jac .*= cb.con_scale .* cb.var_scale'
    return jac[:, cb.fixed_handler.fixed] .= zero(T)
end

function eval_lag_hess_callback!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractMatrix;
    obj_weight = one(T),
) where {T, VT, VI, NLP, FH<:MakeParameter}
    cb.con_buffer .= y .* cb.con_scale
    NLPModels.hess_dense!(cb.nlp, _model_x(cb, x), cb.con_buffer, hess; obj_weight = obj_weight * cb.obj_scale[])
    _scale_hess!(cb, hess)
    fixed = cb.fixed_handler.fixed
    hess[:, fixed] .= zero(T)
    hess[fixed, :] .= zero(T)
    _set_diag!(hess, fixed, one(T))
    return hess
end

#=
    Compute bounds' multipliers for fixed variables

    At a KKT solution, the multipliers (y, zl, zu) returned to the user satisfy

    ∇f + ∇cᵀ y - zl + zu = 0

    with (zl, zu) >= 0 for a min problem and (zl, zu) <= 0 for a max problem.
=#

# N.B.: by default do nothing as the bounds' multipliers are computed by the algorithm
"""
    update_z!(cb, x, y, zl, zu, jacl)

Set the bound multipliers of the variables removed from the problem. It does nothing
unless the fixed variables are treated with [`MakeParameter`](@ref).
"""
function update_z!(cb, x, y, zl, zu, jacl) end

function update_z!(cb::AbstractCallback{T, VT, FH}, x, y, zl, zu, jacl) where {T, VT, FH<:MakeParameter}
    fixed_handler = cb.fixed_handler::MakeParameter
    ind_fixed = fixed_handler.fixed
    g_full = fixed_handler.g_full
    jtv = similar(g_full) ; fill!(jtv, zero(T))
    NLPModels.grad!(cb.nlp, x, g_full)       # ∇f
    NLPModels.jtprod!(cb.nlp, x, y, jtv)     # ∇cᵀ y
    g_full .+= jtv                           # ∇f + ∇cᵀ y
    g_fixed = @inbounds(view(g_full, ind_fixed))
    zl[ind_fixed] .= cb.obj_sign .* max.(zero(T), cb.obj_sign .* g_fixed)
    zu[ind_fixed] .= cb.obj_sign .* max.(zero(T), .-cb.obj_sign .* g_fixed)
    return
end

function _set_diag!(A, inds, a)
    @inbounds @simd for i in inds
        A[i, i] = a
    end
end
