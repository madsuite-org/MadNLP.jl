# Workspace of the robust restoration phase

mutable struct RobustRestorer{T, VT}
    obj_val_R::T
    f_R::VT
    x_ref::VT

    theta_ref::T
    D_R::VT
    obj_val_R_trial::T

    pp::VT
    nn::VT
    zp::VT
    zn::VT

    dpp::VT
    dnn::VT
    dzp::VT
    dzn::VT

    pp_trial::VT
    nn_trial::VT

    inf_pr_R::T
    inf_du_R::T
    inf_compl_R::T

    mu_R::T
    tau_R::T
    zeta::T

    filter::Vector{Tuple{T,T}}

    n_feasible_returns::Int

    # feasibility fallback
    n_rescues::Int
    infeasible_seen::Bool
    x_last::VT
    c_last::VT
    g_fb::VT
    x_prev_fb::VT
    g_prev_fb::VT
    # Gauss-Newton fallback
    d_fb::VT
    s_fb::VT
    p_fb::VT
    w_fb::VT
    q_fb::VT
    r_fb::VT
end

# State of the watchdog line search: the reference iterate and search direction it rolls back
# to, the reference values of the acceptance tests, and the step counters.
mutable struct WatchdogState{T, VT}
    in_watchdog::Bool
    shortened_iter::Int
    trial_iter::Int
    x_ref::VT
    y_ref::VT
    zl_ref::VT
    zu_ref::VT
    xl_ref::VT
    xu_ref::VT
    c_ref::VT
    obj_val_ref::T
    theta_ref::T
    varphi_ref::T
    varphi_d_ref::T
    # barrier objective and directional derivative at the reference, as a + μ b
    varphi_ref_affine::Tuple{T, T}
    varphi_d_ref_affine::Tuple{T, T}
    d_ref::VT
end

abstract type AbstractInertiaCorrector end
struct InertiaAuto <: AbstractInertiaCorrector end
# After the dual block has needed regularization in 3 consecutive iterations, the Jacobian is
# taken as degenerate and δ_c is applied from the first factorization, as in Ipopt.
mutable struct InertiaBased <: AbstractInertiaCorrector
    degen_iters::Int
    jac_degenerate::Bool
end
InertiaBased() = InertiaBased(0, false)
struct InertiaIgnore <: AbstractInertiaCorrector end

"""
    InertiaNegativeCurvature

Inertia correction of the condensed system (`SparseCondensedKKTSystem`) that does not take the
regularized step when the Hessian needed a perturbation δ_w. The factorization of the
regularized matrix, which `InertiaBased` produces, becomes the preconditioner of CG on the
unregularized condensed matrix K: CG that converges gives the Newton step of K; CG that meets a
direction p with pᵀKp ≤ 0 stops, and p, of the sign that makes it a descent direction for the
condensed model and of the length of the regularized primal step, becomes the primal step, the
other steps being recovered from it (`solve_kkt_with!`). CG that does neither within
`npc_cg_max_iter` steps leaves the regularized step. Other KKT systems use `InertiaBased`.
"""
mutable struct InertiaNegativeCurvature <: AbstractInertiaCorrector
    base::InertiaBased
    dual_step::Bool         # false: a negative-curvature step moves the primal variables only
    composite::Bool         # true: the step is d_reg + τ Z p, Z p in the null space of the equality rows
    in_restoration::Bool    # set while the restoration phase computes its step
    ldl::Bool               # true: one LDLᵀ of the unregularized matrix per iteration (InertiaLDLNegativeCurvature)
    steihaug::Bool          # with ldl: truncated PCG (Steihaug–Toint) on K instead of the modified step
    npc_steps::Int          # iterations that took a direction of negative curvature
    newton_steps::Int       # iterations where CG converged on the unregularized matrix
    fallback_steps::Int     # iterations that kept the regularized step
    cg_iters::Int
    boundary_steps::Int     # InertiaLDLSteihaug: CG stopped on the trust-region boundary
    maxiter_steps::Int      # InertiaLDLSteihaug: CG ran out of iterations
    # InertiaLDLSteihaug, adaptive: the current radius factor (NaN before the first step), the kind
    # of the previous Steihaug stop, consecutive boundary/curvature stops, and δ_w fallbacks
    radius::Float64
    last_stop::Symbol
    streak::Int
    regularized_steps::Int
    nonmonotone::Int        # truncated MinAres: steps where ‖x_k‖_M decreased (Mike's question)
    delta::Float64          # npc_radius_rule = :tr: the absolute trust-region radius (NaN before the first step)
    last_norm::Float64      # ‖x‖_M of the last subproblem solution
    kry::Any                # GLTR: this iteration's Lanczos data (Q, T, β, Δ), for re-solves; nothing otherwise
    resolves::Int           # GLTR re-solves (trust-region backtracking) in this iteration
    total_resolves::Int
    dcarry::Float64         # npc_carry_shift: the δ_w of the next one-factorization iteration
    dlast::Float64          # npc_carry_shift: the last δ_w > 0 that gave the right inertia
    csucc::Int              # npc_carry_shift: right inertias in a row at the current δ_w
    last_rq::Float64        # curvature dᵀKd/dᵀd of the last detected direction (NaN: none)
    dused::Float64          # npc_carry_shift: δ of the previous iteration (NaN: wrong inertia there)
    eqc::Float64            # npc_carry_eq: the equality shift carried to the next factorization (0: base)
    dtrace::Vector{NTuple{4,Float64}}   # npc_carry_shift, per iteration: (δ, num_neg, branch, barrier error)
    npc_log::Vector{NTuple{5,Float64}}  # per curvature detection: (λ₁, largest Ritz value, |v₁|, dᵀKd/dᵀd, dᵀKd/dᵀ|diag K|d)
end
InertiaNegativeCurvature(dual_step = true, composite = false, ldl = false, steihaug = false) =
    InertiaNegativeCurvature(InertiaBased(), dual_step, composite, false, ldl, steihaug, 0, 0, 0, 0, 0, 0, NaN, :none, 0, 0, 0, NaN, NaN, nothing, 0, 0, 0.0, 0.0, 0, NaN, NaN, 0.0, NTuple{4,Float64}[], NTuple{5,Float64}[])

"""
    InertiaLDLSteihaug

One `LDLᵀ` of the unregularized condensed matrix K per iteration (set `cholmod_algorithm = LDL`).
With the right inertia the step is Newton's. Otherwise, truncated preconditioned CG
(Steihaug–Toint) on K itself, preconditioned by M = L|D|Lᵀ, in the trust region
‖x‖_M ≤ Δ, Δ = `npc_radius_factor` ‖M⁻¹b‖_M: CG that converges gives the Newton step of K; CG that
meets pᵀKp ≤ 0 or the boundary stops on the boundary along p. The other variables follow from the
primal step by the condensed back-substitution. No regularization is factorized; a failed
factorization falls back to `InertiaBased`.
"""
struct InertiaLDLSteihaug <: AbstractInertiaCorrector end

"""
    InertiaLDLNegativeCurvature

One factorization per iteration of the condensed system, an `LDLᵀ` of the unregularized matrix K
(set `cholmod_algorithm = LDL`). With the right inertia the step is Newton's. With negative pivots,
no regularization is factorized: the step is the modified Newton step of L|D|Lᵀ (`|D|` of the
pivots, `solve_abs_linear_system!`), plus τ Z p for the direction p = W Pᵀ L⁻ᵀ eᵢ of the most
negative pivot (pᵀ K p = dᵢ), projected on the null space of the equality rows as in
[`InertiaNegativeCurvatureComposite`](@ref). The multipliers are those of the modified step. A
factorization that fails falls back to `InertiaBased`.
"""
struct InertiaLDLNegativeCurvature <: AbstractInertiaCorrector end

"""
    InertiaNegativeCurvatureComposite

[`InertiaNegativeCurvature`](@ref) whose step keeps the regularized step and adds the curvature
only in the null space of the equality rows: d = d_reg + τ Z p, Z p = p - J_eqᵀ (J_eq J_eqᵀ)⁻¹ J_eq p,
so that the linearized constraints move as with d_reg; the slacks of the inequality rows follow
J Z p and the multipliers those of d_reg. The sign of Z p makes it a descent direction for the
condensed model at d_reg and τ minimizes the regularized model along it.
"""
struct InertiaNegativeCurvatureComposite <: AbstractInertiaCorrector end

"""
    InertiaNegativeCurvaturePrimal

[`InertiaNegativeCurvature`](@ref) whose negative-curvature step leaves the multipliers (constraint
and bound duals) fixed: the variables move along the direction, the slacks of the inequality rows
along J dx.
"""
struct InertiaNegativeCurvaturePrimal <: AbstractInertiaCorrector end
struct InertiaFree{
    T,
    VT <: AbstractVector{T},
    KKTVec <: AbstractKKTVector{T, VT}
} <: AbstractInertiaCorrector
    p0::KKTVec
    d0::KKTVec
    t::VT
    wx::VT
    g::VT
end


"""
    AbstractBarrierUpdate{T}

Abstraction used to implement the different rules to update the barrier parameter.
The barrier is updated using either a monotone rule or an adaptive rule.

"""
abstract type AbstractBarrierUpdate{T} end

"""
    MonotoneUpdate{T} <: AbstractBarrierUpdate{T}

Update the barrier parameter using the classical Fiacco-McCormick monotone rule.

"""
@kwdef mutable struct MonotoneUpdate{T} <: AbstractBarrierUpdate{T}
    mu_init::T = 1e-1
    mu_min::T = 1e-11
    mu_superlinear_decrease_power::T = 1.5
    mu_linear_decrease_factor::T = .2
end
function MonotoneUpdate(tol::T, barrier_tol_factor) where T
    return MonotoneUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end

"""
    AbstractAdaptiveUpdate{T} <: AbstractBarrierUpdate{T}

Abstraction used to implement the adaptive barrier updates described in [Nocedal2009].

## References
[Nocedal2009] Nocedal, J., Wächter, A., & Waltz, R. A. (2009).
Adaptive barrier update strategies for nonlinear interior methods.
SIAM Journal on Optimization, 19(4), 1674-1693.

"""
abstract type AbstractAdaptiveUpdate{T} <: AbstractBarrierUpdate{T} end

# The state of an adaptive barrier update during a solve: in free mode it applies its rule, and it
# falls back to the monotone rule when the iterates make no progress; `n_update` counts the updates
# by the rule, and `kkt_ref` is the KKT error when the monotone mode began. It is kept in the solver,
# so that the update itself holds only options.
mutable struct AdaptiveBarrierState
    free_mode::Bool
    n_update::Int
    kkt_ref::Float64
end
AdaptiveBarrierState() = AdaptiveBarrierState(true, 0, Inf)

"""
    QualityFunctionUpdate{T} <: AbstractAdaptiveUpdate{T}

Find the barrier parameter using a quality function encoding the ℓ1-norm of the KKT violations.
At each IPM iteration, the minimum of the quality function is found using a golden-section search algorithm.

If no sufficient progress is made, the barrier falls back to a monotone rule, in which the barrier
parameter decreases at most by `monotone_mu_decrease_max` per iteration. It returns to the free mode
once the line search has added a filter entry and the KKT error is below `kkt_reduction` times its
value when the monotone mode began, or, if the constraint violation is at most `theta_min`, once the
barrier subproblem is solved.

The new barrier parameter is `σ μ_avg`, with `μ_avg` the average complementarity and `σ` at least
`sigma_min`; it is also at least `μ / mu_decrease_max`, with `μ` the current barrier parameter
(no bound by default).

## References
The algorithm is described in [Nocedal2009, Section 4].

"""
@kwdef mutable struct QualityFunctionUpdate{T} <: AbstractAdaptiveUpdate{T}
    mu_init::T = 1e-1
    mu_min::T = 1e-11
    mu_max::T = 1e5
    sigma_min::T = 1e-6
    sigma_max::T = 1e2
    sigma_tol::T = 1e-2
    gamma::T = 1.0
    max_gs_iter::Int = 8
    # the barrier parameter decreases at most by this factor per iteration (Inf: no bound)
    mu_decrease_max::T = Inf
    # For non-free mode
    mu_superlinear_decrease_power::T = 1.5
    mu_linear_decrease_factor::T = 0.2
    globalization::Bool = true
    kkt_reduction::T = 0.9
    monotone_mu_decrease_max::T = 1000.0
end
function QualityFunctionUpdate(tol::T, barrier_tol_factor) where T
    return QualityFunctionUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end

"""
    LOQOUpdate{T} <: AbstractAdaptiveUpdate{T}

Find the barrier parameter using the rule used in the LOQO solver.
The rule is explicit in [Nocedal2009, Eq (3.6)].

If no sufficient progress is made, the barrier falls back to a monotone rule. It returns to the
free mode as described for [`QualityFunctionUpdate`](@ref).

## References
The algorithm is described in [Nocedal2009, Section 3].

"""
@kwdef mutable struct LOQOUpdate{T} <: AbstractAdaptiveUpdate{T}
    mu_init::T = 1e-1
    mu_min::T = 1e-11
    mu_max::T = 1e5
    gamma::T = 0.1 # scale factor
    r::T = .95 # Steplength param
    mu_superlinear_decrease_power::T = 1.5
    mu_linear_decrease_factor::T = 0.2
    globalization::Bool = true
    kkt_reduction::T = 0.9
end
function LOQOUpdate(tol::T, barrier_tol_factor) where T
    return LOQOUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end
