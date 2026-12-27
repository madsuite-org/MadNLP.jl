"""
    SparseKKTSystem{T, VT, MT, QN} <: AbstractReducedKKTSystem{T, VT, MT, QN}

Implement the [`AbstractReducedKKTSystem`](@ref) in sparse COO format.

"""
struct SparseKKTSystem{T, VT, MT, QN, LS, VI, VI32, OPS} <: AbstractReducedKKTSystem{T, VT, MT, QN}
    hess::VT
    jac_callback::VT
    jac::VT
    quasi_newton::QN
    reg::VT
    pr_diag::VT
    du_diag::VT
    l_diag::ActiveVector{T, VT}
    u_diag::ActiveVector{T, VT}
    l_lower::ActiveVector{T, VT}
    u_lower::ActiveVector{T, VT}
    # Augmented system
    aug_raw::SparseMatrixCOO{T, Int32, VT, VI32}
    aug_com::MT
    aug_csc_map::Union{Nothing, VI}
    # Hessian
    hess_raw::SparseMatrixCOO{T, Int32, VT, VI32}
    hess_com::MT
    hess_csc_map::Union{Nothing, VI}
    # Jacobian
    jac_raw::SparseMatrixCOO{T, Int32, VT, VI32}
    jac_com::MT
    jac_csc_map::Union{Nothing, VI}
    # LinearSolver
    linear_solver::LS
    # Info
    ind_ineq::VI
    ind_lb::ActiveVector{Int, VI}
    ind_ub::ActiveVector{Int, VI}
    # operators for the products with hess_com and jac_com
    ops::OPS
end

# The data shared by the sparse augmented KKT systems, built from a SparseCallback
function _sparse_augmented_data(
    cb::SparseCallback{T,VT},
        linear_solver::Type{LS},
        hessian_approximation::Type{HA} = ExactHessian;
        opt_linear_solver = default_options(linear_solver),
    qn_options=QuasiNewtonOptions(),
    kkt_scaler::AbstractScaler=NoScaler(),
        primal_shift = NoShift(),
        dual_shift = NoShift(),
        kkt_ordering::AbstractOrdering = DefaultOrdering(),
        linear_solver_barrier::Val = Val(true),
    ) where {T, VT, LS, HA}

    n_slack = length(cb.ind_ineq)
    # Deduce KKT size.

    n = cb.nvar
    m = cb.ncon
    # Evaluate sparsity pattern
    jac_sparsity_I = create_array(cb, Int32, cb.nnzj)
    jac_sparsity_J = create_array(cb, Int32, cb.nnzj)
    jac_sparsity_callback!(cb, jac_sparsity_I, jac_sparsity_J)

    quasi_newton = create_quasi_newton(hessian_approximation, cb, n; options=qn_options)
    hess_sparsity_I, hess_sparsity_J = build_hessian_structure(cb, hessian_approximation)

    nlb = length(cb.ind_lb)
    nub = length(cb.ind_ub)

    force_lower_triangular!(hess_sparsity_I,hess_sparsity_J)

    ind_ineq = cb.ind_ineq

    n_slack = length(ind_ineq)
    n_jac = length(jac_sparsity_I)
    n_hess = length(hess_sparsity_I)
    n_tot = n + n_slack

    aug_vec_length = n_tot+m
    aug_mat_length = n_tot+m+n_hess+n_jac+n_slack

    I = create_array(cb, Int32, aug_mat_length)
    J = create_array(cb, Int32, aug_mat_length)
    V = VT(undef, aug_mat_length)
    fill!(V, zero(T))  # Need to initiate V to avoid NaN

    offset = n_tot+n_jac+n_slack+n_hess+m

    I[1:n_tot] .= 1:n_tot
    I[n_tot+1:n_tot+n_hess] = hess_sparsity_I
    I[n_tot+n_hess+1:n_tot+n_hess+n_jac] .= (jac_sparsity_I.+n_tot)
    I[n_tot+n_hess+n_jac+1:n_tot+n_hess+n_jac+n_slack] .= ind_ineq .+ n_tot
    I[n_tot+n_hess+n_jac+n_slack+1:offset] .= (n_tot+1:n_tot+m)

    J[1:n_tot] .= 1:n_tot
    J[n_tot+1:n_tot+n_hess] = hess_sparsity_J
    J[n_tot+n_hess+1:n_tot+n_hess+n_jac] .= jac_sparsity_J
    J[n_tot+n_hess+n_jac+1:n_tot+n_hess+n_jac+n_slack] .= (n+1:n+n_slack)
    J[n_tot+n_hess+n_jac+n_slack+1:offset] .= (n_tot+1:n_tot+m)

    pr_diag = _madnlp_unsafe_wrap(V, n_tot)
    du_diag = _madnlp_unsafe_wrap(V, m, n_jac + n_slack + n_hess + n_tot + 1)

    reg = VT(undef, n_tot)
    l_diag = similar_active(VT, cb.ind_lb)
    u_diag = similar_active(VT, cb.ind_ub)
    l_lower = similar_active(VT, cb.ind_lb)
    u_lower = similar_active(VT, cb.ind_ub)

    hess = _madnlp_unsafe_wrap(V, n_hess, n_tot + 1)
    jac = _madnlp_unsafe_wrap(V, n_jac + n_slack, n_hess + n_tot + 1)
    jac_callback = _madnlp_unsafe_wrap(V, n_jac, n_hess + n_tot + 1)

    aug_raw = SparseMatrixCOO(aug_vec_length,aug_vec_length,I,J,V)
    jac_raw = SparseMatrixCOO(
        m, n_tot,
        Int32[jac_sparsity_I; ind_ineq],
        Int32[jac_sparsity_J; n+1:n+n_slack],
        jac,
    )

    hess_raw = SparseMatrixCOO(
        n_tot, n_tot,
        hess_sparsity_I,
        hess_sparsity_J,
        hess,
    )

    aug_com, aug_csc_map = coo_to_csc(aug_raw)
    jac_com, jac_csc_map = coo_to_csc(jac_raw)
    hess_com, hess_csc_map = coo_to_csc(hess_raw)

    # tell the linear solver the saddle-point partition before it analyzes
    _np = length(pr_diag)
    _linear_solver = _barrier(
        linear_solver_barrier, create_kkt_linear_solver(
            linear_solver,
            aug_com, _np; opt = opt_linear_solver, kkt_scaler, primal_shift, dual_shift, kkt_ordering
    ))

    return (;
        hess, jac_callback, jac, quasi_newton, reg, pr_diag, du_diag,
        l_diag, u_diag, l_lower, u_lower,
        aug_raw, aug_com, aug_csc_map,
        hess_raw, hess_com, hess_csc_map,
        jac_raw, jac_com, jac_csc_map,
        linear_solver = _linear_solver,
        ind_ineq, n_tot,
        ops = KKTOperators(operator(hess_com, 'N'), operator(hess_com, 'T'), operator(jac_com, 'N'), operator(jac_com, 'T')),
    )
end

# Build KKT system directly from SparseCallback
function create_kkt_system(
        ::Type{SparseKKTSystem}, cb::SparseCallback, linear_solver::Type;
        hessian_approximation = ExactHessian, kwargs...,
    )
    return _sparse_kkt_system(cb, _sparse_augmented_data(cb, linear_solver, hessian_approximation; kwargs...))
end
create_kkt_system(
    ::Type{SparseKKTSystem}, cb::SparseCallback, ::Type{LS}, ::Type{HA}, opt_linear_solver, qn_options; kwargs...,
) where {LS, HA} =
    _sparse_kkt_system(cb, _sparse_augmented_data(cb, LS, HA; opt_linear_solver, qn_options, kwargs...))
function _sparse_kkt_system(cb::SparseCallback, d)
    return SparseKKTSystem(
        d.hess, d.jac_callback, d.jac, d.quasi_newton, d.reg, d.pr_diag, d.du_diag,
        d.l_diag, d.u_diag, d.l_lower, d.u_lower,
        d.aug_raw, d.aug_com, d.aug_csc_map,
        d.hess_raw, d.hess_com, d.hess_csc_map,
        d.jac_raw, d.jac_com, d.jac_csc_map,
        d.linear_solver,
        d.ind_ineq, cb.ind_lb, cb.ind_ub,
        d.ops,
    )
end

num_variables(kkt::SparseKKTSystem) = length(kkt.pr_diag)

function build_kkt!(kkt::SparseKKTSystem)
    transfer!(kkt.aug_com, kkt.aug_raw, kkt.aug_csc_map)
end

