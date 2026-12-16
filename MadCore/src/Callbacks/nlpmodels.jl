#=
    MadNLP wrappers

    MadNLP adapts any AbstractNLPModel to avoid numerical issues.
    The `AbstractNLPModel` is wrapped as a `SparseCallback` or as a `DenseCallback`
    (if both nlp.meta.sparse_jacobian and nlp.meta.sparse_hessian are set to false).

    The wrapper reformulates the model by:
    1. scaling the objective and the constraints.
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

    Case #5. `fixed_variable_treatment=HoldFixed`
        Keep the fixed variables without bounds, held at their values (see `HoldFixed`).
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
struct MakeParameter{T, VT,VI} <: AbstractFixedVariableTreatment
    free::VI
    fixed::VI
    free_index::VI  # of each variable among the free ones, 0 for a fixed one (sparse callbacks only)
    ind_jac_free::VI
    ind_hess_free::VI
    hash_x::Base.RefValue{T}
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
    HoldFixed{VT} <: AbstractFixedVariableTreatment

Keep the fixed variables ``x = x_{fixed}`` as variables without bounds, held at ``x_{fixed}``:
their columns of the Jacobian, rows and columns of the Hessian and entries of the gradient are
zero, and their diagonal entries of the KKT system are one, so that their steps are zero.

Unlike [`MakeParameter`](@ref), which removes them, and [`RelaxBound`](@ref), which relaxes
them, `HoldFixed` solves for the fixed variables exactly and keeps the dimensions of the problem:
which variables are fixed may then change in `reset!`.
"""
struct HoldFixed{VT} <: AbstractFixedVariableTreatment
    hess_keep::VT  # of the nonzeros of the Hessian, zero in the rows and columns of the held variables
    g_full::VT     # buffers to recover the multipliers of the fixed bounds
    jtv_full::VT
end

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
    HoldEquality <: AbstractEqualityTreatment

Give every constraint a slack, and hold the slack of an equality constraint ``g(x) = b`` at
``b``: its coupling with the constraint is zero and its diagonal entry of the KKT system is one,
so that its step is zero and the constraint is ``g(x) - b = 0``.

Unlike [`RelaxEquality`](@ref), `HoldEquality` enforces the equality constraints exactly; unlike
[`EnforceEquality`](@ref), which gives slacks only to the inequality constraints, it keeps the
dimensions of the problem when a constraint changes between an equality and an inequality: which
constraints are equalities may then change in `reset!`.
"""
struct HoldEquality <: AbstractEqualityTreatment end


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
        VB <: AbstractVector{Bool},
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
    # the Jacobian's and the Hessian's patterns as `reset!` reads them from the model, to check them
    pattern::NTuple{4, VI}

    obj_scale::Base.RefValue{T}
    obj_sign::Base.RefValue{T} # constant during a solve: read at construction and by `initialize!`
    # whether the scales were computed for the model; `reset!` clears it unless asked to keep them
    scaled::Base.RefValue{Bool}
    con_scale::VT
    jac_scale::VT

    fixed_handler::FH
    equality_handler::EH

    ind_eq::VI
    ind_ineq::VI
    ind_fixed::ActiveVector{Int, VI}
    ind_lb::ActiveVector{Int, VI}
    ind_ub::ActiveVector{Int, VI}
    ind_llb::ActiveVector{Int, VI}
    ind_uub::ActiveVector{Int, VI}
    # the slacks whose constraints have neither bound finite, as CasADi passes for a constraint
    # switched off
    ind_free::ActiveVector{Int, VI}
    # the numbers of finite bounds of the variables: the first entries of `ind_lb` and `ind_ub`
    nlb_var::Base.RefValue{Int}
    nub_var::Base.RefValue{Int}
    refills::ActiveRefills{VI}  # of the index sets, in `reset!`
    bound_equal::VB  # whether the bounds of each variable and constraint are equal
    # under HoldFixed or HoldEquality, one entry per variable, then per slack: 0 if held at its
    # value, 1 otherwise; empty under the other treatments
    keep::VT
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
        VB <: AbstractVector{Bool},
} <: AbstractCallback{T,VT, FH}
    nlp::I
    nvar::Int
    ncon::Int

    con_buffer::VT
    grad_buffer::VT

    obj_scale::Base.RefValue{T}
    obj_sign::Base.RefValue{T} # constant during a solve: read at construction and by `initialize!`
    # whether the scales were computed for the model; `reset!` clears it unless asked to keep them
    scaled::Base.RefValue{Bool}
    con_scale::VT

    fixed_handler::FH
    equality_handler::EH

    ind_eq::VI
    ind_ineq::VI
    ind_fixed::ActiveVector{Int, VI}
    ind_lb::ActiveVector{Int, VI}
    ind_ub::ActiveVector{Int, VI}
    ind_llb::ActiveVector{Int, VI}
    ind_uub::ActiveVector{Int, VI}
    # the slacks whose constraints have neither bound finite, as CasADi passes for a constraint
    # switched off
    ind_free::ActiveVector{Int, VI}
    # the numbers of finite bounds of the variables: the first entries of `ind_lb` and `ind_ub`
    nlb_var::Base.RefValue{Int}
    nub_var::Base.RefValue{Int}
    refills::ActiveRefills{VI}  # of the index sets, in `reset!`
    bound_equal::VB  # whether the bounds of each variable and constraint are equal
    # under HoldFixed or HoldEquality, one entry per variable, then per slack: 0 if held at its
    # value, 1 otherwise; empty under the other treatments
    keep::VT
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
    set_obj_scale!(obj_scale, f, max_gradient)

Set `obj_scale[]` so that the scaled objective gradient `f` has an infinity norm of at
most `max_gradient`. The scaling factor is at most 1.
"""
function set_obj_scale!(obj_scale, f::VT, max_gradient) where {T,VT<:AbstractVector{T}}
    return obj_scale[] = min(one(T), max_gradient / norm(f, Inf))
end

"""
    set_con_scale_sparse!(con_scale, jac_I, jac_buffer, max_gradient)

Set `con_scale` so that each row of the Jacobian, stored in coordinate format with row
indices `jac_I` and values `jac_buffer`, has an infinity norm of at most `max_gradient`.
The scaling factors are at most 1.
"""
function set_con_scale_sparse!(
    con_scale::VT,
    jac_I,
    jac_buffer,
    max_gradient,
) where {T,VT<:AbstractVector{T}}
    fill!(con_scale, one(T))
    update_con_scale_sparse!(con_scale, jac_I, jac_buffer)
    return map!(x -> min(one(T), max_gradient / x), con_scale, con_scale)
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
    max_gradient,
) where {T,VT<:AbstractVector{T}}
    return con_scale .=
        min.(
            one(T),
            max_gradient ./ mapreduce(abs, max, jac_buffer, dims = 2, init = one(T)),
        )
end

# The entries of the free variables `free` (of `n` variables) in the Jacobian's and the Hessian's
# coordinates: their positions, and their coordinates with the free variables numbered `1:length(free)`.
function _free_entries(free, n, jac_I, jac_J, hess_I, hess_J)
    map_full_to_free = similar(jac_I, n) ; fill!(map_full_to_free, 0)
    map_full_to_free[free] .= 1:length(free)
    isfree = map_full_to_free .> 0
    ind_jac_free = findall(@view(isfree[jac_J]))
    ind_hess_free = findall(@view(isfree[hess_I]) .&& @view(isfree[hess_J]))
    return ind_jac_free, ind_hess_free, jac_I[ind_jac_free], map_full_to_free[jac_J[ind_jac_free]],
        map_full_to_free[hess_I[ind_hess_free]], map_full_to_free[hess_J[ind_hess_free]], map_full_to_free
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
    ind_jac_free, ind_hess_free, Ji, Jj, Hi, Hj, free_index = _free_entries(free, n, jac_I, jac_J, hess_I, hess_J)

    nnzh = length(ind_hess_free)
    resize!(hess_I, nnzh)
    resize!(hess_J, nnzh)
    copyto!(hess_I, Hi)
    copyto!(hess_J, Hj)

    nnzj = length(ind_jac_free)
    resize!(jac_I, nnzj)
    resize!(jac_J, nnzj)
    copyto!(jac_I, Ji)
    copyto!(jac_J, Jj)

    x_full = copy(lvar)

    fixed_handler = MakeParameter(
        free,
        fixed,
        free_index,
        ind_jac_free,
        ind_hess_free,
        Ref(NaN),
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
            similar(fixed, 0),
            Ref(NaN),
            similar(lvar, 0),
            similar(lvar, n),
        )
    end
end

function create_sparse_fixed_handler(fixed_variable_treatment::Type{HoldFixed}, nlp, jac_I, jac_J, hess_I, hess_J, hess_buffer)
    return _hold_fixed(nlp, length(hess_I)), get_nvar(nlp), get_nnzj(nlp.meta), get_nnzh(nlp.meta)
end

create_dense_fixed_handler(fixed_variable_treatment::Type{HoldFixed}, nlp) = _hold_fixed(nlp, 0)

function _hold_fixed(nlp, nnzh)
    lvar = get_lvar(nlp)
    T = eltype(lvar)
    return HoldFixed(fill!(similar(lvar, nnzh), one(T)), fill!(similar(lvar), zero(T)), fill!(similar(lvar), zero(T)))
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

# Masks as lazy broadcasts, which allocate nothing: `_held_mask` marks the equal finite bounds,
# whose variable or slack is held
_lazy(f, args...) = Broadcast.instantiate(Broadcast.broadcasted(f, args...))
_is_held(l, u) = (l == u) & (l != -oftype(l, Inf)) & (u != oftype(u, Inf))
_held_mask(l, u) = _lazy(_is_held, l, u)

"""
    parse_indexes(lvar, uvar, lcon, ucon, equality_treatment)

Return the index sets of the slacks and of the finite bounds of the variables (with bounds
`lvar` and `uvar`) and of the slacks.
"""
function parse_indexes(lvar::AbstractVector{T}, uvar, lcon, ucon, equality_treatment) where {T}
    m = length(lcon)
    if m > 0 && equality_treatment == EnforceEquality
        is_equality = lcon .== ucon
        ind_eq = findall(is_equality)
        ind_ineq = findall(~, is_equality)
    else
        ind_eq = similar(lvar, Int, 0)
        ind_ineq = similar(lvar, Int, m) .= 1:m
    end
    ls, us = @inbounds(view(lcon, ind_ineq)), @inbounds(view(ucon, ind_ineq))

    # which bounds are finite may change in `reset!`: the index sets have room for every variable
    # (and slack)
    nx, ns = length(lvar), length(ind_ineq)
    nlb_var, nub_var = Ref(0), Ref(0)
    ind_llb = refill_active!(empty_active(lvar, nx), _lazy(_lower_only, lvar, uvar))
    ind_uub = refill_active!(empty_active(lvar, nx), _lazy(_upper_only, lvar, uvar))
    ind_lb = refill_active!(empty_active(lvar, nx + ns), _lazy(_finite_lower, lvar), _lazy(_finite_lower, ls); split = nlb_var)
    ind_ub = refill_active!(empty_active(lvar, nx + ns), _lazy(_finite_upper, uvar), _lazy(_finite_upper, us); split = nub_var)
    ind_free = refill_active!(empty_active(lvar, ns), _lazy(_neither_finite, ls, us))
    refills = ActiveRefills(lvar, nx + ns)

    return (; ind_eq, ind_ineq, ind_lb, ind_ub, ind_llb, ind_uub, ind_free, nlb_var, nub_var, refills)
end

# The indices of the fixed variables. Under `RelaxBound` and `HoldFixed` they may change in `reset!`,
# so the index set has room for every variable.
_fixed_indexes(::AbstractFixedVariableTreatment, lvar, uvar) = active_indices(findall(lvar .== uvar))
_fixed_indexes(::Union{RelaxBound, HoldFixed}, lvar, uvar) = refill_active!(empty_active(lvar, length(lvar)), _held_mask(lvar, uvar))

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
    pattern = (copy(jac_I), copy(jac_J), copy(hess_I), copy(hess_J))  # as `reset!` reads them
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
    ind_fixed = _fixed_indexes(fixed_handler, lvar, uvar)
    if length(ind_fixed) > 0 && fixed_variable_treatment == MakeParameter
        ind_free = findall(lvar .< uvar)
        # Remove fixed variables from problem's formulation
        lvar = lvar[ind_free]
        uvar = uvar[ind_free]
    end

    indexes = parse_indexes(lvar, uvar, lcon, ucon, equality_treatment)

    cb = SparseCallback(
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
        pattern,
        obj_scale,
        Ref(_obj_sign(T, nlp)),
        Ref(false),
        con_scale,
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
        indexes.ind_free,
        indexes.nlb_var,
        indexes.nub_var,
        indexes.refills,
        _built_equal(nlp),
        _keep(fixed_handler, equality_handler, x0, nx + length(indexes.ind_ineq)),
    )
    _update_indexes!(cb)  # hold the variables and slacks as `reset!` does
    return cb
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
    ind_fixed = _fixed_indexes(fixed_handler, lvar, uvar)

    cb = DenseCallback(
        nlp,
        n,
        m,
        con_buffer,
        grad_buffer,
        obj_scale,
        Ref(_obj_sign(T, nlp)),
        Ref(false),
        con_scale,
        fixed_handler,
        equality_handler,
        indexes.ind_eq,
        indexes.ind_ineq,
        ind_fixed,
        indexes.ind_lb,
        indexes.ind_ub,
        indexes.ind_llb,
        indexes.ind_uub,
        indexes.ind_free,
        indexes.nlb_var,
        indexes.nub_var,
        indexes.refills,
        _built_equal(nlp),
        _keep(fixed_handler, equality_handler, x0, n + length(indexes.ind_ineq)),
    )
    _update_indexes!(cb)  # hold the variables and slacks as `reset!` does
    return cb
end

# Under HoldFixed or HoldEquality, the mask of the variables and slacks that move, all at first.
# Of the model's vector type under every treatment, so that the callback's type does not depend on
# the treatment chosen at run time.
function _keep(fixed_handler, equality_handler, x0, n)
    return fill!(similar(x0, _holds(fixed_handler, equality_handler) ? n : 0), one(eltype(x0)))
end
_holds(fixed_handler, equality_handler) = fixed_handler isa HoldFixed || equality_handler isa HoldEquality
_holds(cb::AbstractCallback) = _holds(cb.fixed_handler, cb.equality_handler)

# The parts of the mask of the variables, under HoldFixed, and of the slacks, under HoldEquality
_keep_variables(cb::AbstractCallback) = cb.fixed_handler isa HoldFixed ? view(cb.keep, 1:cb.nvar) : nothing
_keep_slacks(cb::AbstractCallback) = cb.equality_handler isa HoldEquality ? view(cb.keep, (cb.nvar + 1):length(cb.keep)) : nothing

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
function treat_equality_initialize!(::Union{RelaxEquality, HoldEquality}, rhs, lcon, ucon)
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

function treat_fixed_variable_initialize!(
        cb::SparseCallback{T, VT, VI, NLP, FH}, x0, lvar, uvar,
    ) where {T, VT, VI, NLP, FH <: MakeParameter}
    fixed = cb.fixed_handler.fixed
    cb.fixed_handler.x_full[fixed] .= view(get_lvar(cb.nlp), fixed)
    cb.fixed_handler.hash_x[] = T(NaN) # so that the next evaluation copies its point into `x_full`
    return
end

function _built_equal(nlp)
    equal = _bound_equal!(similar(get_lvar(nlp), Bool, get_nvar(nlp) + get_ncon(nlp)), nlp)
    return copyto!(similar(get_lvar(_user_model(nlp)), Bool, length(equal)), equal)
end
function _bound_equal!(equal, nlp)
    nvar = get_nvar(nlp)
    map!(==, view(equal, 1:nvar), get_lvar(nlp), get_uvar(nlp))
    map!(==, view(equal, (nvar + 1):length(equal)), get_lcon(nlp), get_ucon(nlp))
    return equal
end

# No bound NaN, and each lower bound at most its upper bound once both are relaxed by `tol` as the
# solver relaxes them (`bound_relax_factor`): checked when a solver is built and in `reset!`
function _check_bounds(nlp::AbstractNLPModel, tol)
    for (kind, l, u) in (("variable", get_lvar(nlp), get_uvar(nlp)), ("constraint", get_lcon(nlp), get_ucon(nlp)))
        if !_all((l, u) -> _consistent(l, u, tol), l, u)
            i = findfirst(!, Broadcast.materialize(_lazy((l, u) -> _consistent(l, u, tol), l, u)))
            li, ui = only(Array(view(l, i:i))), only(Array(view(u, i:i)))  # on a GPU too
            throw(ArgumentError("the bounds of $kind $i are inconsistent: lower $li, upper $ui (a lower bound above its upper bound, an infinite bound on the wrong side, or NaN)"))
        end
    end
    return
end
# `false` for NaN, as are the comparisons
function _consistent(l, u, tol)
    l != oftype(l, Inf) && u != -oftype(u, Inf) || return false
    relax(x, t) = isfinite(x) ? x + max(one(x), abs(x)) * t : x
    return relax(l, -tol) <= relax(u, tol)
end

# The patterns are queried through `cb.nlp`, so that they come in the solver's array type
_check_sparsity(cb::DenseCallback, nlp) = nothing
function _check_sparsity(cb::SparseCallback, nlp)
    get_nnzj(nlp) == length(cb.jac_buffer) && get_nnzh(nlp) == length(cb.hess_buffer) ||
        throw(ArgumentError("the numbers of nonzeros of the Jacobian or the Hessian differ from those the solver was built for; build a new solver for the changed model"))
    jac_I, jac_J, hess_I, hess_J = cb.pattern
    length(jac_I) > 0 && NLPModels.jac_structure!(cb.nlp, jac_I, jac_J)
    length(hess_I) > 0 && NLPModels.hess_structure!(cb.nlp, hess_I, hess_J)
    _same_pattern(cb.fixed_handler, cb, jac_I, jac_J, hess_I, hess_J) ||
        throw(ArgumentError("the sparsity pattern of the Jacobian or the Hessian differs from the one the solver was built for; build a new solver for the changed model"))
    return
end
function _same_pattern(fixed_handler::AbstractFixedVariableTreatment, cb, jac_I, jac_J, hess_I, hess_J)
    return jac_I == cb.jac_I && jac_J == cb.jac_J && hess_I == cb.hess_I && hess_J == cb.hess_J
end
# Under MakeParameter, the entries of the free variables are those kept at construction, numbered
# among the free variables as the callback's (views of the patterns, not of views of them, which
# would copy)
function _same_pattern(fixed_handler::MakeParameter, cb, jac_I, jac_J, hess_I, hess_J)
    f, ind_jac, ind_hess = fixed_handler.free_index, fixed_handler.ind_jac_free, fixed_handler.ind_hess_free
    jf, hfi, hfj = view(f, jac_J), view(f, hess_I), view(f, hess_J)
    return _count(>(0), jf) == length(ind_jac) && _count((i, j) -> (i > 0) & (j > 0), hfi, hfj) == length(ind_hess) &&
        _all(==, view(jac_I, ind_jac), cb.jac_I) && _all(==, view(f, view(jac_J, ind_jac)), cb.jac_J) &&
        _all(==, view(f, view(hess_I, ind_hess)), cb.hess_I) && _all(==, view(f, view(hess_J, ind_hess)), cb.hess_J)
end

# `reset!` checks which bounds are equal, that is, which variables are fixed and which constraints
# are equalities, against those recorded at construction (`_check_structure`), then records them
# (`_update_bounds!`), which recomputes the index sets of the bounds. They must stay the same,
# except under the treatments that relax them into narrow ranges (`RelaxBound`, `RelaxEquality`) or
# keep them in the KKT system (`HoldFixed`, `HoldEquality`); see `_equal_counts`. Which bounds are
# finite may change.
_equal_counts(::AbstractFixedVariableTreatment) = true
_equal_counts(::Union{RelaxBound, HoldFixed}) = false
_equal_counts(::AbstractEqualityTreatment) = true
_equal_counts(::Union{RelaxEquality, HoldEquality}) = false
_same_equal(equal, l, u, treatment) = !_equal_counts(treatment) || _all((e, l, u) -> e == (l == u), equal, l, u)
# `all(f.(As...))` without allocating `f.(As...)`: `mapreduce` over the lazy broadcast reduces it
# in place, on the CPU and on a GPU (where `all` would index element by element)
_all(f, As...) = mapreduce(identity, &, Broadcast.instantiate(Broadcast.broadcasted(f, As...)); init = true)
_count(f, As...) = mapreduce(Int, +, Broadcast.instantiate(Broadcast.broadcasted(f, As...)); init = 0)

function _check_structure(cb::AbstractCallback)
    nlp = _user_model(cb.nlp)
    nvar, ncon = get_nvar(nlp), get_ncon(nlp)
    nvar + ncon == length(cb.bound_equal) && ncon == cb.ncon ||
        throw(ArgumentError("the numbers of variables or constraints differ from those the solver was built for; build a new solver for the changed model"))
    vars, cons = view(cb.bound_equal, 1:nvar), view(cb.bound_equal, (nvar + 1):(nvar + ncon))
    _same_equal(vars, get_lvar(nlp), get_uvar(nlp), cb.fixed_handler) &&
        _same_equal(cons, get_lcon(nlp), get_ucon(nlp), cb.equality_handler) ||
        throw(ArgumentError("which variables are fixed or which constraints are equalities differ from what the solver was built for; build a new solver for the changed model (under `fixed_variable_treatment = RelaxBound` or `HoldFixed` which variables are fixed may change, and under `equality_treatment = RelaxEquality` or `HoldEquality` which constraints are equalities)"))
    _check_sparsity(cb, nlp)
    return
end

function _update_bounds!(cb::AbstractCallback)
    nlp = _user_model(cb.nlp)
    get_nvar(nlp) + get_ncon(nlp) == length(cb.bound_equal) && _bound_equal!(cb.bound_equal, nlp)
    _update_indexes!(cb)
    return
end
function _update_indexes!(cb::AbstractCallback)
    lvar, uvar = get_lvar(cb.nlp), get_uvar(cb.nlp)
    r = cb.refills  # on a GPU, the counts are read together, at the end
    cb.fixed_handler isa Union{RelaxBound, HoldFixed} && refill_active!(r, cb.ind_fixed, _held_mask(lvar, uvar))
    # the variables of the solver (under MakeParameter, the free ones) and the slacks
    lv, uv = _solver_bounds(cb, lvar, uvar)
    ls = @inbounds(view(get_lcon(cb.nlp), cb.ind_ineq))
    us = @inbounds(view(get_ucon(cb.nlp), cb.ind_ineq))
    # the variables with one finite bound; a held variable has two
    refill_active!(r, cb.ind_llb, _lazy(_lower_only, lv, uv))
    refill_active!(r, cb.ind_uub, _lazy(_upper_only, lv, uv))
    refill_active!(r, cb.ind_free, _lazy(_neither_finite, ls, us))
    # the finite bounds, without those of the held variables and slacks
    if _holds(cb)
        _hold_equal!(_keep_variables(cb), lv, uv)
        _hold_equal!(_keep_slacks(cb), ls, us)
        _fold_held!(cb)
        keep_v = view(cb.keep, 1:cb.nvar)
        keep_s = view(cb.keep, (cb.nvar + 1):length(cb.keep))
        refill_active!(r, cb.ind_lb, _lazy(_kept_lower, lv, keep_v), _lazy(_kept_lower, ls, keep_s); split = cb.nlb_var)
        refill_active!(r, cb.ind_ub, _lazy(_kept_upper, uv, keep_v), _lazy(_kept_upper, us, keep_s); split = cb.nub_var)
    else
        refill_active!(r, cb.ind_lb, _lazy(_finite_lower, lv), _lazy(_finite_lower, ls); split = cb.nlb_var)
        refill_active!(r, cb.ind_ub, _lazy(_finite_upper, uv), _lazy(_finite_upper, us); split = cb.nub_var)
    end
    finish_refills!(r)
    return
end
# Under HoldFixed, a SparseCallback zeroes the Jacobian columns and the Hessian rows and columns of
# the held variables through `jac_scale` and `hess_keep`, which the evaluations multiply by anyway
_fold_held!(cb::AbstractCallback) = nothing
function _fold_held!(cb::SparseCallback{T, VT, VI, NLP, FH}) where {T, VT, VI, NLP, FH <: HoldFixed}
    keep = cb.keep  # not `_keep_variables(cb)`: indexing a view with `jac_J` would allocate
    # `@inbounds`: on a GPU, checking the indices of the patterns would reduce them, and allocate
    cb.jac_scale .= @inbounds(view(cb.con_scale, cb.jac_I)) .* @inbounds(view(keep, cb.jac_J))
    cb.fixed_handler.hess_keep .= @inbounds(view(keep, cb.hess_I)) .* @inbounds(view(keep, cb.hess_J))
    return
end
# `keep` is 0 where the bounds are equal; a bound is in the index sets if finite and not held
_hold_equal!(::Nothing, l, u) = nothing
_hold_equal!(keep::AbstractVector, l, u) = (keep .= .!_is_held.(l, u); nothing)
_kept_lower(l, keep) = (l != -oftype(l, Inf)) & !iszero(keep)
_kept_upper(u, keep) = (u != oftype(u, Inf)) & !iszero(keep)
_finite_lower(l) = l != -oftype(l, Inf)
_finite_upper(u) = u != oftype(u, Inf)
_neither_finite(l, u) = !_finite_lower(l) & !_finite_upper(u)
_lower_only(l, u) = _finite_lower(l) & !_finite_upper(u)

# The multiplier of a constraint with neither bound finite is zero, also when given in `y0`
function _zero_free_multipliers!(y, cb::AbstractCallback)
    @inbounds(view(y, @inbounds(view(cb.ind_ineq, cb.ind_free)))) .= zero(eltype(y))
    return y
end
_upper_only(l, u) = !_finite_lower(l) & _finite_upper(u)

# The bounds of the solver's variables. Under MakeParameter, a SparseCallback has removed the fixed
# variables, and a DenseCallback, which keeps them, drops their bounds.
_solver_bounds(cb::AbstractCallback, lvar, uvar) = (lvar, uvar)
function _solver_bounds(cb::DenseCallback{T, VT, VI, NLP, FH}, lvar, uvar) where {T, VT, VI, NLP, FH <: MakeParameter}
    return _lazy((l, u) -> ifelse(l == u, -T(Inf), l), lvar, uvar), _lazy((l, u) -> ifelse(l == u, T(Inf), u), lvar, uvar)
end
function _solver_bounds(cb::SparseCallback{T, VT, VI, NLP, FH}, lvar, uvar) where {T, VT, VI, NLP, FH <: MakeParameter}
    free = cb.fixed_handler.free
    return @inbounds(view(lvar, free)), @inbounds(view(uvar, free))
end

function initialize!(
    cb::AbstractCallback,
    x,
    xl,
    xu,
    y0,
    rhs,
    ind_ineq;
    tol = 1e-8,
    bound_push = 1e-2,
    bound_fac = 1e-2,
)
    x0 = variable(x)
    lvar = variable(xl)
    uvar = variable(xu)

    nlp = cb.nlp
    con_buffer = cb.con_buffer
    grad_buffer = cb.grad_buffer
    cb.obj_sign[] = _obj_sign(eltype(cb.con_scale), nlp)

    # in the model's units: `apply_scaling!` scales them next
    x0 .= get_x0(cb)
    y0 .= get_y0(cb) .* cb.obj_sign[]
    lvar .= get_lvar(cb)
    uvar .= get_uvar(cb)
    lcon = get_lcon(nlp)
    ucon = get_ucon(nlp)

    treat_fixed_variable_initialize!(cb, x0, lvar, uvar)

    set_initial_bounds!(lvar, uvar, tol)
    initialize_variables!(x0, lvar, uvar, bound_push, bound_fac)
    _hold_values!(x0, lvar, uvar, _keep_variables(cb), get_lvar(cb))

    _cons!(cb, x0, con_buffer)

    slack(xl) .= @inbounds(view(lcon, ind_ineq))
    slack(xu) .= @inbounds(view(ucon, ind_ineq))
    treat_equality_initialize!(cb.equality_handler, rhs, lcon, ucon)
    copyto!(slack(x), @inbounds(view(con_buffer, ind_ineq)))

    set_initial_bounds!(slack(xl), slack(xu), tol)
    initialize_variables!(slack(x), slack(xl), slack(xu), bound_push, bound_fac)
    _hold_values!(slack(x), slack(xl), slack(xu), _keep_slacks(cb), @inbounds(view(lcon, ind_ineq)))
    return
end

# The held variables and slacks start at their values, which the steps keep, and have no bounds
_hold_values!(x, xl, xu, ::Nothing, values) = x
function _hold_values!(x::AbstractVector{T}, xl, xu, keep::AbstractVector, values) where {T}
    x .= ifelse.(iszero.(keep), values, x)
    xl .= ifelse.(iszero.(keep), -T(Inf), xl)
    xu .= ifelse.(iszero.(keep), T(Inf), xu)
    return x
end

"""
    hold_diagonal!(reg, cb::AbstractCallback)

Set to one the entries of the primal regularization `reg` (of the variables and the slacks) of
the variables held by [`HoldFixed`](@ref) and of the slacks held by [`HoldEquality`](@ref): with
their zero rows and columns, their steps are zero.
"""
function hold_diagonal!(reg::AbstractVector{T}, cb::AbstractCallback) where {T}
    _holds(cb) && (reg .= ifelse.(iszero.(cb.keep), one(T), reg))
    return reg
end

"""
    hold_steps!(ds, cb::AbstractCallback)

Set to zero the entries of `ds`, a step of the slacks, of the slacks held by [`HoldEquality`](@ref).
"""
hold_steps!(ds, cb::AbstractCallback) = _mask!(ds, _keep_slacks(cb))

# Zero the entries, the columns (of a matrix) or the rows and columns (`_mask_symmetric!`) at
# which `keep` is zero. Under HoldFixed: the gradient and, for a DenseCallback, the Jacobian and
# the Hessian; a SparseCallback folds the mask into `jac_scale` and `hess_keep` instead.
_mask!(A, ::Nothing) = A
_mask!(v::AbstractVector, keep::AbstractVector) = (v .= ifelse.(iszero.(keep), zero(eltype(v)), v); v)
_mask!(A::AbstractMatrix, keep::AbstractVector) = (A .= ifelse.(iszero.(keep'), zero(eltype(A)), A); A)
_mask_symmetric!(A, ::Nothing) = A
_mask_symmetric!(A::AbstractMatrix, keep::AbstractVector) = (A .= ifelse.(iszero.(keep) .| iszero.(keep'), zero(eltype(A)), A); A)
_hold_hessian!(hess, fixed_handler) = hess
_hold_hessian!(hess, fixed_handler::HoldFixed) = (hess .*= fixed_handler.hess_keep)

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
_obj_sign(::Type{T}, nlp) where {T} = get_minimize(nlp) ? one(T) : -one(T)
# Getters to unpack solution
unpack_obj(cb::AbstractCallback, obj_val) = cb.obj_sign[] * obj_val ./ cb.obj_scale[]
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
    x_full .= x
end
"""
    unpack_z!(z_full, cb::AbstractCallback, z)

Store in `z_full` the bound multipliers `z` in the sign and scale of the original model.
"""
function unpack_z!(z_full, cb::AbstractCallback, z)
    return z_full .= z .* (cb.obj_sign[] / cb.obj_scale[])
end
"""
    unpack_y!(y_full, cb::AbstractCallback, y)

Store in `y_full` the constraint multipliers `y` in the sign and scale of the original model.
"""
function unpack_y!(y_full, cb::AbstractCallback, y)
    return y_full .= (y .* cb.con_scale) .* (cb.obj_sign[] / cb.obj_scale[])
end

function pack_cons!(c, cb::AbstractCallback, c_full)
    return c .= c_full .* cb.con_scale
end
function pack_x!(x, cb::AbstractCallback, x_full)
    return _set_fixed_values!(cb.fixed_handler, x .= x_full, get_lvar(cb.nlp))
end
function pack_z!(z, cb::AbstractCallback, z_full)
    return z .= z_full .* (cb.obj_scale[] * cb.obj_sign[])
end
function pack_y!(y, cb::AbstractCallback, y_full)
    return y .= y_full .* (cb.obj_scale[] * cb.obj_sign[]) ./ cb.con_scale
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
    update_x!(cb.fixed_handler, x)
    x_full .= cb.fixed_handler.x_full
end
function unpack_z!(z_full, cb::SparseCallback{T, VT, VI, NLP, FH}, z) where {T, VT, VI, NLP, FH<:MakeParameter}
    free = cb.fixed_handler.free
    return z_full[free] .= z .* (cb.obj_sign[] / cb.obj_scale[])
end
function pack_x!(x, cb::SparseCallback{T, VT, VI, NLP, FH}, x_full) where {T, VT, VI, NLP, FH <: MakeParameter}
    return x .= view(x_full, cb.fixed_handler.free)
end
function pack_z!(z, cb::SparseCallback{T, VT, VI, NLP, FH}, z_full) where {T, VT, VI, NLP, FH <: MakeParameter}
    return z .= view(z_full, cb.fixed_handler.free) .* (cb.obj_scale[] * cb.obj_sign[])
end


# Scale a bound, leaving an infinite bound as it is: `Inf * scale` has a `NaN` derivative
# when the scale is a dual number (`Inf * 0`).
_scale_bound(bound, scale) = isfinite(bound) ? bound * scale : bound

"""
    compute_scaling!(cb::AbstractCallback, x, nlp_scaling_max_gradient)

Compute the scaling of the objective and the constraints of `cb` from the gradient and the
Jacobian at `x`, unscaled, and mark the scales as computed ([`apply_scaling!`](@ref) applies them).
"""
function compute_scaling!(cb::SparseCallback, x, nlp_scaling_max_gradient)
    x0 = variable(x)
    unit_scaling!(cb)  # the evaluations below read the scales
    jac = similar(cb.con_buffer, cb.nnzj)
    eval_jac_callback!(cb, x0, jac)
    set_con_scale_sparse!(cb.con_scale, cb.jac_I, jac, nlp_scaling_max_gradient)
    set_jac_scale_sparse!(cb.jac_scale, cb.con_scale, cb.jac_I)
    _fold_held!(cb)
    eval_grad_f_callback!(cb, x0, cb.grad_buffer)
    set_obj_scale!(cb.obj_scale, cb.grad_buffer, nlp_scaling_max_gradient)
    cb.scaled[] = true
    return
end
function compute_scaling!(cb::DenseCallback, x, nlp_scaling_max_gradient)
    x0, nlp = variable(x), cb.nlp
    # N.B.: Allocate jac_buffer here as it is used only once.
    #       GC should take care of it once the scaling has been initialized.
    jac_buffer = similar(cb.grad_buffer, cb.ncon, cb.nvar)
    NLPModels.jac_dense!(nlp, x0, jac_buffer)
    _drop_fixed_columns!(cb.fixed_handler, jac_buffer)
    _mask!(jac_buffer, _keep_variables(cb))
    set_con_scale_dense!(cb.con_scale, jac_buffer, nlp_scaling_max_gradient)
    NLPModels.grad!(nlp, x0, cb.grad_buffer)
    _drop_fixed_columns!(cb.fixed_handler, cb.grad_buffer)
    _mask!(cb.grad_buffer, _keep_variables(cb))
    set_obj_scale!(cb.obj_scale, cb.grad_buffer, nlp_scaling_max_gradient)
    cb.scaled[] = true
    return
end

"""
    unit_scaling!(cb::AbstractCallback)

Set the scales of `cb` to one, as without scaling, and mark them as not computed.
"""
function unit_scaling!(cb::AbstractCallback{T}) where {T}
    cb.obj_scale[] = one(T)
    fill!(cb.con_scale, one(T))
    cb isa SparseCallback && fill!(cb.jac_scale, one(T))
    _fold_held!(cb)
    cb.scaled[] = false
    return
end

"""
    apply_scaling!(cb::AbstractCallback, x, xl, xu, y, rhs, ind_ineq)

Scale `y`, `rhs` and the slacks of `x`, `xl` and `xu`, set by `initialize!` in the model's units, by
the scales of `cb`.
"""
function apply_scaling!(cb::AbstractCallback, x, xl, xu, y0, rhs, ind_ineq)
    con_scale_slk = @inbounds(view(cb.con_scale, ind_ineq))
    y0 .*= cb.obj_scale[] ./ cb.con_scale
    pack_cons!(rhs, cb, rhs)
    slack(x) .*= con_scale_slk
    slack(xl) .= _scale_bound.(slack(xl), con_scale_slk)
    slack(xu) .= _scale_bound.(slack(xu), con_scale_slk)
    return
end

# Under MakeParameter the fixed variables are kept but are not variables of the problem: the
# scaling leaves out their derivatives, as SparseCallback, which removes them, does, and as it
# leaves out those of the variables held by HoldFixed.
_drop_fixed_columns!(fixed_handler::AbstractFixedVariableTreatment, A) = A
_drop_fixed_columns!(fixed_handler::MakeParameter, g::AbstractVector) = (fill!(view(g, fixed_handler.fixed), zero(eltype(g))); g)
_drop_fixed_columns!(fixed_handler::MakeParameter, J::AbstractMatrix) = (fill!(view(J, :, fixed_handler.fixed), zero(eltype(J))); J)

#=
    Callbacks: default
=#

"""
    eval_f_callback(cb::AbstractCallback, x)

Return the scaled objective at `x`. It does not count the evaluation or apply the sign of
the objective; [`eval_f_wrapper`](@ref) does.
"""
function eval_f_callback(cb::AbstractCallback, x::AbstractVector)
    return NLPModels.obj(cb.nlp, x) * cb.obj_scale[]
end

"""
    eval_cons_callback!(cb::AbstractCallback, x, c)

Store in `c` the scaled constraints at `x`.
"""
function eval_cons_callback!(cb::AbstractCallback, x::AbstractVector, c::AbstractVector)
    _cons!(cb, x, c)
    c .*= cb.con_scale
    return c
end
# The constraints, unscaled
_cons!(cb::AbstractCallback, x, c) = NLPModels.cons!(cb.nlp, x, c)

"""
    eval_grad_f_callback!(cb::AbstractCallback, x, grad)

Store in `grad` the scaled objective gradient at `x`.
"""
function eval_grad_f_callback!(
    cb::AbstractCallback{T},
    x::AbstractVector,
    grad::AbstractVector,
) where {T}
    NLPModels.grad!(cb.nlp, x, grad)
    grad .*= cb.obj_scale[]
    _mask!(grad, _keep_variables(cb))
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
    NLPModels.jtprod!(cb.nlp, x, y, jvt)
    _mask!(jvt, _keep_variables(cb))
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
    NLPModels.jac_coord!(cb.nlp, x, jac)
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
        x,
        cb.con_buffer,
        view(hess, 1:nnzh_orig);
        obj_weight = obj_weight * cb.obj_scale[],
    )
    _hold_hessian!(view(hess, 1:nnzh_orig), cb.fixed_handler)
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
    NLPModels.jac_dense!(cb.nlp, x, jac)
    jac .*= cb.con_scale
    return _mask!(jac, _keep_variables(cb))
end

function eval_lag_hess_callback!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractMatrix;
    obj_weight = one(T),
) where {T, VT, VI, NLP, FH}
    NLPModels.hess_dense!(cb.nlp, x, y, hess; obj_weight = obj_weight * cb.obj_scale[])
    return _mask_symmetric!(hess, _keep_variables(cb))
end

#=
    Callback for SparseCallback+MakeParameter
=#

function update_x!(fixed_handler::MakeParameter, x::AbstractVector)
    idx = norm(x, 2)
    if fixed_handler.hash_x[] == idx
        return
    end
    fixed_handler.hash_x[] = idx
    # Update x_full
    free = fixed_handler.free
    fixed_handler.x_full[free] .= x
    return
end

function eval_f_callback(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    update_x!(cb.fixed_handler, x)
    x_full = cb.fixed_handler.x_full
    return NLPModels.obj(cb.nlp, x_full) * cb.obj_scale[]
end

function eval_cons_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    c::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    _cons!(cb, x, c)
    c .*= cb.con_scale
    return c
end
function _cons!(cb::SparseCallback{T, VT, VI, NLP, FH}, x, c) where {T, VT, VI, NLP, FH <: MakeParameter}
    update_x!(cb.fixed_handler, x)
    return NLPModels.cons!(cb.nlp, cb.fixed_handler.x_full, c)
end

function eval_grad_f_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    grad::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    update_x!(cb.fixed_handler, x)
    x_full = cb.fixed_handler.x_full
    g_full = cb.fixed_handler.g_full
    NLPModels.grad!(cb.nlp, x_full, g_full)
    grad .= g_full[cb.fixed_handler.free]
    grad .*= cb.obj_scale[]
    return grad
end

function eval_jac_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    jac::AbstractVector,
) where {T, VT, VI, NLP, FH<:MakeParameter}
    update_x!(cb.fixed_handler, x)
    nnzj_orig = get_nnzj(cb.nlp.meta)
    jac_full = cb.jac_buffer
    x_full = cb.fixed_handler.x_full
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
    update_x!(cb.fixed_handler, x)
    x_full = cb.fixed_handler.x_full
    jvt_full = cb.fixed_handler.g_full
    y = cb.con_buffer
    y .= v .* cb.con_scale
    NLPModels.jtprod!(cb.nlp, x_full, y, jvt_full)
    jvt .= jvt_full[cb.fixed_handler.free]
    return jvt
end

function eval_lag_hess_callback!(
    cb::SparseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractVector;
    obj_weight = one(T),
) where {T, VT, VI, NLP, FH<:MakeParameter}
    update_x!(cb.fixed_handler, x)
    x_full = cb.fixed_handler.x_full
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
    NLPModels.grad!(cb.nlp, x, grad)
    grad .*= cb.obj_scale[]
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
    NLPModels.jac_dense!(cb.nlp, x, jac)
    jac .*= cb.con_scale
    return jac[:, cb.fixed_handler.fixed] .= zero(T)
end

function eval_lag_hess_callback!(
    cb::DenseCallback{T, VT, VI, NLP, FH},
    x::AbstractVector,
    y::AbstractVector,
    hess::AbstractMatrix;
    obj_weight = one(T),
) where {T, VT, VI, NLP, FH<:MakeParameter}
    NLPModels.hess_dense!(cb.nlp, x, y, hess; obj_weight = obj_weight * cb.obj_scale[])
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
    zl[ind_fixed] .= cb.obj_sign[] .* max.(zero(T), cb.obj_sign[] .* g_fixed)
    zu[ind_fixed] .= cb.obj_sign[] .* max.(zero(T), .-cb.obj_sign[] .* g_fixed)
    return
end

function update_z!(cb::AbstractCallback{T, VT, FH}, x, y, zl, zu, jacl) where {T, VT, FH <: HoldFixed}
    fixed_handler = cb.fixed_handler::HoldFixed
    g, jtv = fixed_handler.g_full, fixed_handler.jtv_full
    NLPModels.grad!(cb.nlp, x, g)            # ∇f
    NLPModels.jtprod!(cb.nlp, x, y, jtv)     # ∇cᵀ y
    g .+= jtv
    g_fixed = @inbounds(view(g, cb.ind_fixed))
    @inbounds(view(zl, cb.ind_fixed)) .= cb.obj_sign[] .* max.(zero(T), cb.obj_sign[] .* g_fixed)
    @inbounds(view(zu, cb.ind_fixed)) .= cb.obj_sign[] .* max.(zero(T), .-cb.obj_sign[] .* g_fixed)
    return
end

function _set_diag!(A, inds, a)
    @inbounds @simd for i in inds
        A[i, i] = a
    end
end
