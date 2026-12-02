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

"""
    QualityFunctionUpdate{T} <: AbstractAdaptiveUpdate{T}

Find the barrier parameter using a quality function encoding the ℓ1-norm of the KKT violations.
At each IPM iteration, the minimum of the quality function is found using a golden-section search algorithm.

If no sufficient progress is made, the barrier falls back to a monotone rule. It returns to the
free mode when the current point is acceptable to the line-search filter and either the line
search has added an entry to the filter at the current barrier parameter and the KKT error is
below `kkt_reduction` times its value when the monotone mode began, or the constraint violation
is at most `theta_min` and the barrier subproblem at the current barrier parameter is solved. It also
returns to the free mode after `stall_iter` monotone iterations in a row in which the barrier
parameter has not decreased and the KKT error has not fallen below `kkt_reduction` times its
value at the start of that run.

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
    mu_linear_decrease_factor::T = .2
    free_mode::Bool = true
    globalization::Bool = true
    # the monotone mode is left after a filter entry only once the KKT error is below this
    # factor times kkt_ref, its value when the monotone mode began
    kkt_reduction::T = 0.9
    kkt_ref::T = Inf
    # the monotone mode is also left after stall_iter iterations in a row in which mu has not
    # decreased and the KKT error has not fallen below kkt_reduction times its value at the
    # start of that run
    stall_iter::Int = 15
    stall_count::Int = 0
    stall_kkt::T = Inf
    n_update::Int = 0
end
function QualityFunctionUpdate(tol::T, barrier_tol_factor) where T
    return QualityFunctionUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end

"""
    LOQOUpdate{T} <: AbstractAdaptiveUpdate{T}

Find the barrier parameter using the rule used in the LOQO solver.
The rule is explicit in [Nocedal2009, Eq (3.6)].

If no sufficient progress is made, the barrier falls back to a monotone rule. It returns to the
free mode when the current point is acceptable to the line-search filter and either the line
search has added an entry to the filter at the current barrier parameter and the KKT error is
below `kkt_reduction` times its value when the monotone mode began, or the constraint violation
is at most `theta_min` and the barrier subproblem at the current barrier parameter is solved. It also
returns to the free mode after `stall_iter` monotone iterations in a row in which the barrier
parameter has not decreased and the KKT error has not fallen below `kkt_reduction` times its
value at the start of that run.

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
    mu_linear_decrease_factor::T = .2
    free_mode::Bool = true
    globalization::Bool = true
    # see QualityFunctionUpdate
    kkt_reduction::T = 0.9
    kkt_ref::T = Inf
    stall_iter::Int = 15
    stall_count::Int = 0
    stall_kkt::T = Inf
end
function LOQOUpdate(tol::T, barrier_tol_factor) where T
    return LOQOUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end
