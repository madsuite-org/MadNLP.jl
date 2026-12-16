"""
    SlackEliminatedKKTSystem{K}

The KKT system `K` with the slacks eliminated: a [`SparseKKTSystem`](@ref),
[`ScaledSparseKKTSystem`](@ref), [`SparseUnreducedKKTSystem`](@ref) or [`DenseKKTSystem`](@ref),
e.g. `kkt_system = SlackEliminatedKKTSystem{SparseKKTSystem}`.

A slack ``s_k`` of the constraint ``r`` appears only in its own row, with the diagonal ``Σ_k`` (its
regularization and the barrier terms of its bounds), and in the row of ``r``, with its coupling
``c_k``: ``-1``, or ``0`` for a slack held by [`HoldEquality`](@ref). Eliminating it leaves the
KKT system of `K` without slacks, whose dual diagonal on the row ``r`` gains ``-c_k^2 / Σ_k``.
The slack step comes from the row of the slack, ``Δs_k = (r_{s,k} - c_k Δy_r) / Σ_k``, if
``Σ_k ≥ |c_k|``, and otherwise from the row of the constraint,
``Δs_k = (r_{y,r} - J_r Δx - δ_r Δy_r) / c_k`` with ``δ_r`` its dual diagonal: for a small
``Σ_k``, the first subtracts nearly equal terms and divides the error by ``Σ_k``, which happens when
the multiplier of an inactive constraint is far from its slack's, as after a warm start. The inner
system `K` is built for the
problem without slacks and keeps its own treatment of the variables and of their bounds. Its
pattern does not depend on which constraints are equalities or which slacks are held: under
`HoldEquality`, a held slack only zeroes its term on the diagonal, and costs nothing in the
factorization.

A constraint with neither bound finite, as CasADi passes for a constraint switched off, has a slack
with no barrier term, whose ``Σ_k`` is the regularization only, possibly zero. Its multiplier is held
instead: the row of its slack, without the regularization, gives ``Δy_r = r_{s,k} / c_k``, which
keeps ``y_r`` at zero; the row ``r`` of `K` is decoupled, with ``-1`` on the diagonal, and
``J_r^T Δy_r`` moves to the right-hand side; the slack step comes from the row of the constraint, so
that the slack follows ``g_r(x)``. Which constraints these are may change in `reset!`.

The eliminated slacks are positive pivots: the inertia of the matrix is that of `K` without slacks,
a decoupled row counting as the row of a constraint.
"""
struct SlackEliminatedKKTSystem{
        K, T, VT, MT, QN, KKT <: AbstractKKTSystem{T, VT, MT, QN}, LS, VI, KV,
    } <: AbstractKKTSystem{T, VT, MT, QN}
    inner::KKT             # the KKT system without slacks
    # as in the augmented system, of the variables and the slacks: written by the solver
    reg::VT
    pr_diag::VT
    du_diag::VT
    l_diag::ActiveVector{T, VT}
    u_diag::ActiveVector{T, VT}
    l_lower::ActiveVector{T, VT}
    u_lower::ActiveVector{T, VT}
    coupling::VT           # of the slacks with their constraints
    ind_ineq::VI
    ind_lb::ActiveVector{Int, VI}
    ind_ub::ActiveVector{Int, VI}
    # the numbers of bounds on the variables, kept by the callback: the first entries of `ind_lb` and
    # `ind_ub`, and the bound index sets of the inner system
    nlb::Base.RefValue{Int}
    nub::Base.RefValue{Int}
    linear_solver::LS      # that of the inner system
    quasi_newton::QN
    # vectors of the inner system, for the solves and the products
    inner_w::KV
    inner_x::KV
    # for the steps of the slacks from the rows of their constraints: the right-hand side on those
    # rows, and the product of the Jacobian with the step of the variables
    rhs_ineq::VT
    jac_dx::VT
    # the constraints with neither bound finite, whose multipliers are held: their slacks, kept by the
    # callback, one for each slack whose constraint is one (else zero), and per constraint, zero for
    # them (else one)
    ind_free::ActiveVector{Int, VI}
    free::VT
    row_keep::VT
    # the entries of the Jacobian in the nonzeros of a sparse inner matrix, and their rows (empty for a
    # dense one), to decouple the rows of the free constraints
    jac_nz::VI
    jac_row::VI
    # the held steps of the multipliers, and their product with the transposed Jacobian
    dy_held::VT
    dx_held::VT
end

# The callback of the problem without slacks: no inequality constraint is given a slack, and the
# bounds are those of the variables
function _without_slacks(cb::AbstractCallback, ind_lb, ind_ub)
    fields = map(fieldnames(typeof(cb))) do f
        f === :ind_ineq ? similar(cb.ind_ineq, 0) :
            f === :ind_free ? active_indices(similar(cb.ind_ineq, 0)) :
            f === :ind_lb ? ind_lb :
            f === :ind_ub ? ind_ub : getfield(cb, f)
    end
    return Base.typename(typeof(cb)).wrapper(fields...)
end

# The first `count[]` entries of the bound index set `ind`, those of the variables, with room for
# all `n` variables: which of their bounds are finite, or held, may change
_variable_bounds(ind::ActiveVector, count, n) = active_vector(_madnlp_unsafe_wrap(parent(ind), n), count)

function create_kkt_system(
        ::Type{SlackEliminatedKKTSystem{K}}, cb::AbstractCallback{T, VT}, linear_solver::Type;
        hessian_approximation = ExactHessian, kwargs...,
    ) where {K, T, VT}
    hessian_approximation <: ExactHessian ||
        throw(ArgumentError("SlackEliminatedKKTSystem supports only the exact Hessian"))
    n = cb.nvar
    # the bounds of the variables come first in the bound index sets
    cb_x = _without_slacks(cb, _variable_bounds(cb.ind_lb, cb.nlb_var, n), _variable_bounds(cb.ind_ub, cb.nub_var, n))
    inner = create_kkt_system(K, cb_x, linear_solver; hessian_approximation, kwargs...)
    return _slack_eliminated(K, inner, cb)
end

function _slack_eliminated(::Type{K}, inner::AbstractKKTSystem{T, VT, MT, QN}, cb) where {K, T, VT, MT, QN}
    n, m, ns = cb.nvar, cb.ncon, length(cb.ind_ineq)
    w, x = UnreducedKKTVector(inner), UnreducedKKTVector(inner)
    jac_nz, jac_row = _jacobian_entries(inner, cb.ind_ineq, n, m)
    kkt = SlackEliminatedKKTSystem{K, T, VT, MT, QN, typeof(inner), typeof(inner.linear_solver), typeof(cb.ind_ineq), typeof(w)}(
        inner,
        VT(undef, n + ns), VT(undef, n + ns), VT(undef, m),
        similar_active(VT, cb.ind_lb), similar_active(VT, cb.ind_ub),
        similar_active(VT, cb.ind_lb), similar_active(VT, cb.ind_ub),
        fill!(VT(undef, ns), -one(T)),
        cb.ind_ineq, cb.ind_lb, cb.ind_ub, cb.nlb_var, cb.nub_var,
        inner.linear_solver, inner.quasi_newton,
        w, x,
        VT(undef, ns), VT(undef, m),
        cb.ind_free, VT(undef, ns), VT(undef, m), jac_nz, jac_row,
        fill!(VT(undef, m), zero(T)), fill!(VT(undef, n), zero(T)),
    )
    return _find_free_constraints!(kkt)
end

# The positions in the nonzeros of the inner matrix of the entries of the Jacobian, those of the rows
# of the constraints and the columns of the variables, and their rows
function _jacobian_entries(inner::Union{SparseKKTSystem, ScaledSparseKKTSystem, SparseUnreducedKKTSystem}, ind, n, m)
    I, J = Array(inner.aug_raw.I), Array(inner.aug_raw.J)
    entries = findall(k -> n < I[k] <= n + m && J[k] <= n, eachindex(I))
    nz = Array(inner.aug_csc_map)[entries]
    return copyto!(similar(ind, length(nz)), nz), copyto!(similar(ind, length(entries)), I[entries] .- n)
end
_jacobian_entries(inner::DenseKKTSystem, ind, n, m) = (similar(ind, 0), similar(ind, 0))

# The masks of the constraints with neither bound finite, from the callback's index set
function _find_free_constraints!(kkt::SlackEliminatedKKTSystem{K, T}) where {K, T}
    fill!(kkt.free, zero(T))
    @inbounds(view(kkt.free, kkt.ind_free)) .= one(T)
    fill!(kkt.row_keep, one(T))
    @inbounds(view(kkt.row_keep, kkt.ind_ineq)) .= one(T) .- kkt.free
    return kkt
end
_has_free(kkt::SlackEliminatedKKTSystem) = !isempty(kkt.ind_free)

# The rows of the free constraints, decoupled in the inner matrix: their entries of the Jacobian zero
function _decouple_free_rows!(inner::Union{SparseKKTSystem, ScaledSparseKKTSystem, SparseUnreducedKKTSystem}, kkt)
    @inbounds(view(nonzeros(inner.aug_com), kkt.jac_nz)) .*= @inbounds(view(kkt.row_keep, kkt.jac_row))
    return
end
function _decouple_free_rows!(inner::DenseKKTSystem, kkt)
    n, m = _nvar(kkt), length(kkt.row_keep)
    view(inner.aug_com, (n + 1):(n + m), 1:n) .*= kkt.row_keep
    view(inner.aug_com, 1:n, (n + 1):(n + m)) .*= transpose(kkt.row_keep)
    return
end

holds_variables(::Type{<:SlackEliminatedKKTSystem{K}}) where {K} = holds_variables(K)
is_dense_kkt(::Type{<:SlackEliminatedKKTSystem{K}}) where {K} = is_dense_kkt(K)
holds_slacks(::Type{<:SlackEliminatedKKTSystem}) = true

num_variables(kkt::SlackEliminatedKKTSystem) = length(kkt.pr_diag)
Base.size(kkt::SlackEliminatedKKTSystem) = size(kkt.inner)
Base.size(kkt::SlackEliminatedKKTSystem, dim::Int) = size(kkt.inner, dim)
get_kkt(kkt::SlackEliminatedKKTSystem) = get_kkt(kkt.inner)
block_structure(kkt::SlackEliminatedKKTSystem) = block_structure(kkt.inner)
is_inertia_correct(kkt::SlackEliminatedKKTSystem, num_pos, num_zero, num_neg) =
    is_inertia_correct(kkt.inner, num_pos, num_zero, num_neg)
should_regularize_dual(kkt::SlackEliminatedKKTSystem, num_pos, num_zero, num_neg) =
    should_regularize_dual(kkt.inner, num_pos, num_zero, num_neg)
inertia_retry!(kkt::SlackEliminatedKKTSystem, k, inf_pr, tol) = inertia_retry!(kkt.inner, k, inf_pr, tol)
factorize_kkt!(kkt::SlackEliminatedKKTSystem) = factorize_kkt!(kkt.inner)

get_jacobian(kkt::SlackEliminatedKKTSystem) = get_jacobian(kkt.inner)
get_hessian(kkt::SlackEliminatedKKTSystem) = get_hessian(kkt.inner)
nnz_jacobian(kkt::SlackEliminatedKKTSystem) = nnz_jacobian(kkt.inner)
compress_hessian!(kkt::SlackEliminatedKKTSystem) = compress_hessian!(kkt.inner)
function compress_jacobian!(kkt::SlackEliminatedKKTSystem{K, T}, keep_slacks = nothing) where {K, T}
    keep_slacks === nothing ? fill!(kkt.coupling, -one(T)) : (kkt.coupling .= .-keep_slacks)
    return compress_jacobian!(kkt.inner)
end

function jtprod!(y::AbstractVector, kkt::SlackEliminatedKKTSystem, x::AbstractVector)
    n = _nvar(kkt)
    jtprod!(view(y, 1:n), kkt.inner, x)
    view(y, (n + 1):length(y)) .= kkt.coupling .* @inbounds(view(x, kkt.ind_ineq))
    return y
end

function initialize!(kkt::SlackEliminatedKKTSystem{K, T}) where {K, T}
    fill!(kkt.reg, one(T))
    fill!(kkt.pr_diag, one(T))
    fill!(kkt.du_diag, zero(T))
    fill!(kkt.l_lower, zero(T))
    fill!(kkt.u_lower, zero(T))
    # with the signs the solver writes: `xl - x` and `x - xu`
    fill!(kkt.l_diag, -one(T))
    fill!(kkt.u_diag, -one(T))
    # not `coupling`: as the Jacobian of the other systems, it keeps the held slacks uncoupled
    return initialize!(kkt.inner)
end

function reset!(kkt::SlackEliminatedKKTSystem; reanalyze::Bool = false)
    _find_free_constraints!(kkt)  # which bounds are finite or held may have changed
    fill!(kkt.dy_held, zero(eltype(kkt.pr_diag)))  # as in a new system
    fill!(kkt.dx_held, zero(eltype(kkt.pr_diag)))
    # the entries past the new bound counts are not overwritten by the next copies
    fill!(full(kkt.inner_w), zero(eltype(kkt.pr_diag)))
    fill!(full(kkt.inner_x), zero(eltype(kkt.pr_diag)))
    reset!(kkt.inner; reanalyze)
    return kkt
end

# The parts of the variables and of the slacks
_nvar(kkt::SlackEliminatedKKTSystem) = length(kkt.pr_diag) - length(kkt.ind_ineq)
_slacks(v, kkt::SlackEliminatedKKTSystem) = view(v, (_nvar(kkt) + 1):length(kkt.pr_diag))
# The entries of a bound vector that belong to the slacks: those after the first `k`, of the variables
_slack_bounds(v::ActiveVector, k) = view(parent(v), (k + 1):length(v))

# The solver writes `l_diag` and `u_diag` as `xl - x` and `x - xu`; ScaledSparseKKTSystem takes
# their opposites
_bound_sign(::AbstractKKTSystem) = 1
_bound_sign(::ScaledSparseKKTSystem) = -1

function set_aug_diagonal!(kkt::SlackEliminatedKKTSystem)
    # the diagonal of the variables and the slacks, as in the augmented system
    copyto!(kkt.pr_diag, kkt.reg)
    @inbounds(view(kkt.pr_diag, kkt.ind_lb)) .-= kkt.l_lower ./ kkt.l_diag
    @inbounds(view(kkt.pr_diag, kkt.ind_ub)) .-= kkt.u_lower ./ kkt.u_diag
    # the variables and their bounds, to the inner system
    inner, σ = kkt.inner, _bound_sign(kkt.inner)
    copyto!(inner.reg, 1, kkt.reg, 1, length(inner.reg))
    inner.l_diag .= σ .* view(parent(kkt.l_diag), 1:kkt.nlb[])
    inner.u_diag .= σ .* view(parent(kkt.u_diag), 1:kkt.nub[])
    inner.l_lower .= view(parent(kkt.l_lower), 1:kkt.nlb[])
    inner.u_lower .= view(parent(kkt.u_lower), 1:kkt.nub[])
    return set_aug_diagonal!(inner)
end

function regularize_diagonal!(kkt::SlackEliminatedKKTSystem, primal, dual)
    kkt.reg .+= primal
    kkt.pr_diag .+= primal
    kkt.du_diag .-= dual
    return regularize_diagonal!(kkt.inner, primal, dual)
end

function build_kkt!(kkt::SlackEliminatedKKTSystem{K, T}) where {K, T}
    du = kkt.inner.du_diag
    du .= kkt.du_diag
    # a free constraint's row decoupled, with -1 on the diagonal (its Σ may be zero)
    du_s = @inbounds(view(du, kkt.ind_ineq))
    du_s .= ifelse.(iszero.(kkt.free), du_s .- kkt.coupling .^ 2 ./ _slacks(kkt.pr_diag, kkt), -one(T))
    build_kkt!(kkt.inner)
    _has_free(kkt) && _decouple_free_rows!(kkt.inner, kkt)
    # the matrix holds the eliminated diagonal; the inner `mul!`, which reads `du_diag`, then applies
    # the uneliminated one, without adding and removing c²/Σ, which is large when Σ is small
    copyto!(du, kkt.du_diag)
    return
end

# Copy the parts of the variables, the constraints and the bounds of the variables between a vector
# of the KKT system and a vector of the inner system
function _copy_parts!(dest::AbstractKKTVector, src::AbstractKKTVector, n, nlb, nub)
    copyto!(primal(dest), 1, primal(src), 1, n)
    copyto!(dual(dest), dual(src))
    copyto!(parent(dual_lb(dest)), 1, parent(dual_lb(src)), 1, nlb)
    copyto!(parent(dual_ub(dest)), 1, parent(dual_ub(src)), 1, nub)
    return dest
end

function solve_kkt!(kkt::SlackEliminatedKKTSystem{K, T}, w::AbstractKKTVector) where {K, T}
    n, nlb, nub = _nvar(kkt), kkt.nlb[], kkt.nub[]
    Σs, c, free = _slacks(kkt.pr_diag, kkt), kkt.coupling, kkt.free
    ws, wy_s = _slacks(primal(w), kkt), @inbounds(view(dual(w), kkt.ind_ineq))
    ilb, iub = _slack_bounds(kkt.ind_lb, nlb), _slack_bounds(kkt.ind_ub, nub)
    zl, zu = _slack_bounds(dual_lb(w), nlb), _slack_bounds(dual_ub(w), nub)
    # the bounds of the slacks, then the slacks, eliminated
    @inbounds(view(primal(w), ilb)) .-= zl ./ _slack_bounds(kkt.l_diag, nlb)
    @inbounds(view(primal(w), iub)) .-= zu ./ _slack_bounds(kkt.u_diag, nub)
    copyto!(kkt.rhs_ineq, wy_s)
    # a free constraint holds its multiplier, with the step Δy = r_s / c from the row of its slack
    # without the regularization: the right-hand side of its decoupled row is -Δy, and Jᵀ Δy moves to
    # that of the variables
    if _has_free(kkt)
        @inbounds(view(kkt.dy_held, kkt.ind_ineq)) .= ifelse.(iszero.(free), zero(T), ws ./ c)
        jtprod!(kkt.dx_held, kkt.inner, kkt.dy_held)
        view(primal(w), 1:n) .-= kkt.dx_held
    end
    wy_s .= ifelse.(iszero.(free), wy_s .- c .* ws ./ Σs, .-ws ./ c)
    # the system without slacks
    _copy_parts!(kkt.inner_w, w, n, nlb, nub)
    solve_kkt!(kkt.inner, kkt.inner_w)
    _copy_parts!(w, kkt.inner_w, n, nlb, nub)
    # the steps of the slacks, from the row of the slack or of the constraint (see the docstring),
    # and of the duals of their bounds
    _jprod!(kkt.jac_dx, kkt.inner, view(primal(w), 1:n))
    jdx, δ = @inbounds(view(kkt.jac_dx, kkt.ind_ineq)), @inbounds(view(kkt.du_diag, kkt.ind_ineq))
    # (a held slack, with `c` zero, takes the first: the second divides by one, not by zero; a free
    # constraint's slack the second)
    ws .= ifelse.(
        (Σs .>= abs.(c)) .& iszero.(free), (ws .- c .* wy_s) ./ Σs,
        (kkt.rhs_ineq .- jdx .- δ .* wy_s) ./ ifelse.(iszero.(c), one.(c), c),
    )
    zl .= (.-zl .+ _slack_bounds(kkt.l_lower, nlb) .* @inbounds(view(primal(w), ilb))) ./ _slack_bounds(kkt.l_diag, nlb)
    zu .= (zu .- _slack_bounds(kkt.u_lower, nub) .* @inbounds(view(primal(w), iub))) ./ _slack_bounds(kkt.u_diag, nub)
    return w
end

# The product with the KKT matrix with the slacks: that of the inner system, without the term of the
# eliminated slacks on its dual diagonal, and the rows and columns of the slacks and of their bounds
function mul!(w::AbstractKKTVector{T}, kkt::SlackEliminatedKKTSystem, x::AbstractKKTVector, alpha = one(T), beta = zero(T)) where {T}
    n, nlb, nub = _nvar(kkt), kkt.nlb[], kkt.nub[]
    c = kkt.coupling
    xs, xy_s = _slacks(primal(x), kkt), @inbounds(view(dual(x), kkt.ind_ineq))
    ws, wy_s = _slacks(primal(w), kkt), @inbounds(view(dual(w), kkt.ind_ineq))
    _copy_parts!(kkt.inner_x, x, n, nlb, nub)
    _copy_parts!(kkt.inner_w, w, n, nlb, nub)
    mul!(kkt.inner_w, kkt.inner, kkt.inner_x, alpha, beta)
    _copy_parts!(w, kkt.inner_w, n, nlb, nub)
    wy_s .+= alpha .* c .* xs
    # (a free constraint's slack without its regularization, as `solve_kkt!` solves)
    ws .= beta .* ws .+ alpha .* (ifelse.(iszero.(kkt.free), _slacks(kkt.reg, kkt), zero(T)) .* xs .+ c .* xy_s)
    # the bounds of the slacks, as in kktmul!
    ilb, iub = _slack_bounds(kkt.ind_lb, nlb), _slack_bounds(kkt.ind_ub, nub)
    xzl, xzu = _slack_bounds(dual_lb(x), nlb), _slack_bounds(dual_ub(x), nub)
    wzl, wzu = _slack_bounds(dual_lb(w), nlb), _slack_bounds(dual_ub(w), nub)
    @inbounds(view(primal(w), ilb)) .-= alpha .* xzl
    @inbounds(view(primal(w), iub)) .+= alpha .* xzu
    wzl .= beta .* wzl .+ alpha .* (@inbounds(view(primal(x), ilb)) .* _slack_bounds(kkt.l_lower, nlb) .- xzl .* _slack_bounds(kkt.l_diag, nlb))
    wzu .= beta .* wzu .+ alpha .* (@inbounds(view(primal(x), iub)) .* _slack_bounds(kkt.u_lower, nub) .+ xzu .* _slack_bounds(kkt.u_diag, nub))
    return w
end

# The product of the Jacobian of an inner system, without slacks, with the step `x` of the variables
_jprod!(y, kkt::Union{SparseKKTSystem, ScaledSparseKKTSystem, SparseUnreducedKKTSystem}, x) = mul!(y, kkt.jac_com, x)
_jprod!(y, kkt::DenseKKTSystem, x) = mul!(y, kkt.jac, x)

function mul_hess_blk!(wx, kkt::SlackEliminatedKKTSystem, t)
    n = _nvar(kkt)
    mul_hess_blk!(view(wx, 1:n), kkt.inner, view(t, 1:n))
    _slacks(wx, kkt) .= _slacks(t, kkt) .* _slacks(kkt.pr_diag, kkt)
    return wx
end
