"""
    madnlp(model::AbstractNLPModel; options...)

Build a [`MadNLPSolver`](@ref) and solve it using
the interior-point method. Return the solution
as a [`MadNLPExecutionStats`](@ref).

The model is wrapped in a `MadNLP.ModelBarrier`, so the solver code compiled for one
model is reused for any other model with the same element and vector types. Pass
`specialize_model = true` to compile the solver for the concrete model type instead
(needed for `juliac --trim`, which requires static dispatch).

"""
function madnlp(@nospecialize(model::AbstractNLPModel); specialize_model::Bool = false, kwargs...)
    # By default the model is wrapped in a ModelBarrier, so the solver's type does not
    # depend on the model type and its compiled code is shared across models. The
    # specialized path goes through invokelatest so that the default path never compiles
    # a solver for the concrete model type.
    specialize_model && return Base.invokelatest(_madnlp, model; kwargs...)
    # The barrier's element and vector types are not known here, so call through
    # invokelatest: this method then has no backedges to invalidate, and the call runs
    # the `_madnlp` compiled for the concrete barrier type.
    return Base.invokelatest(_madnlp, ModelBarrier(model); kwargs...)
end

function _madnlp(nlp::AbstractNLPModel; kwargs...)
    solver = MadNLPSolver(nlp; kwargs...)
    # The solver type depends on runtime options, so it is not inferred here. A direct
    # call would make inference compile solve! for the abstract MadNLPSolver type, and
    # loading any package that adds methods reached from it would invalidate madnlp.
    # invokelatest is opaque to inference; solve! is compiled for the concrete type.
    return Base.invokelatest(solve!, solver)
end

function initialize!(solver::AbstractMadNLPSolver{T}) where T

    nlp = get_nlp(solver)
    opt = get_opt(solver)

    # Initializing variables
    @trace(get_logger(solver),"Initializing variables.")
    initialize!(
        get_cb(solver),
        get_x(solver),
        get_xl(solver),
        get_xu(solver),
        get_y(solver),
        get_rhs(solver),
        get_ind_ineq(solver);
        tol=opt.bound_relax_factor,
        bound_push=opt.bound_push,
        bound_fac=opt.bound_fac,
    )
    fill!(get_jacl(solver), zero(T))
    fill!(get_zl_r(solver), T(opt.bound_mult_init_val))
    fill!(get_zu_r(solver), T(opt.bound_mult_init_val))

    # Initializing scaling factors
    if opt.nlp_scaling
        set_scaling!(
            get_cb(solver),
            get_x(solver),
            get_xl(solver),
            get_xu(solver),
            get_y(solver),
            get_rhs(solver),
            get_ind_ineq(solver),
            opt.nlp_scaling_max_gradient
        )
    end

    # Initializing KKT system
    initialize!(get_kkt(solver))

    # Initializing jacobian and gradient
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    eval_grad_f_wrapper!(solver, get_f(solver),get_x(solver))


    @trace(get_logger(solver),"Initializing constraint duals.")
    if !get_opt(solver).dual_initialized
        initialize_dual(solver, opt.dual_initialization_method)
    end

    # Initializing
    set_obj_val!(solver, eval_f_wrapper(solver, get_x(solver)))
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver))
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))

    theta = get_theta(get_c(solver))
    set_theta_max!(solver, T(1e4)*max(one(T),theta))
    set_theta_min!(solver, T(1e-4)*max(one(T),theta))
    set_mu!(solver, get_opt(solver).barrier.mu_init)
    set_tau!(solver, max(get_opt(solver).tau_min,one(T)-get_opt(solver).barrier.mu_init))
    push!(get_filter(solver), (get_theta_max(solver),-T(Inf)))

    return REGULAR
end

abstract type DualInitializeOptions end
struct DualInitializeSetZero <: DualInitializeOptions end
struct DualInitializeLeastSquares <: DualInitializeOptions end

function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeSetZero}) where T
    fill!(get_y(solver), zero(T))
end
function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeLeastSquares}) where T
    set_initial_rhs!(solver, get_kkt(solver))
    factorize_wrapper!(solver)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver)
    )
    ny = norm(dual(get_d(solver)), T(Inf))
    return if !is_solved || !isfinite(ny) || ny > get_opt(solver).constr_mult_init_max
        fill!(get_y(solver), zero(T))
    else
        copyto!(get_y(solver), dual(get_d(solver)))
    end
end

function reinitialize!(solver::AbstractMadNLPSolver{T}) where T
    variable(get_x(solver)) .= get_x0(get_nlp(solver))

    set_obj_val!(solver, eval_f_wrapper(solver, get_x(solver)))
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver))
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))

    theta = get_theta(get_c(solver))
    set_theta_max!(solver, T(1e4)*max(one(T),theta))
    set_theta_min!(solver, T(1e-4)*max(one(T),theta))
    set_mu!(solver, get_opt(solver).barrier.mu_init)
    set_tau!(solver, max(get_opt(solver).tau_min,one(T)-get_opt(solver).barrier.mu_init))
    empty!(get_filter(solver))
    if get_RR(solver) !== nothing
        get_RR(solver).n_feasible_returns = 0
        get_RR(solver).n_rescues = 0
        get_RR(solver).infeasible_seen = false
    end
    get_cnt(solver).tiny_step = false
    push!(get_filter(solver), (get_theta_max(solver),-T(Inf)))

    return REGULAR
end

# major loops ---------------------------------------------------------
"""
    solve!(
        solver::AbstractMadNLPSolver,
        stats::MadNLPExecutionStats;
        kwargs...
    )

Solve the problem formulated inside `solver`. Return the solution
in `stats` by modifying inplace the values. The options are specified in `kwargs`.

"""
solve!(solver::AbstractMadNLPSolver; kwargs...) = solve!(solver, MadNLPExecutionStats(solver); kwargs...)
function solve!(
    solver::AbstractMadNLPSolver,
    stats::MadNLPExecutionStats;
    kwargs...
)
    if !isempty(kwargs)
        @warn(get_logger(solver),"The options set during resolve may not have an effect")
        set_options!(get_opt(solver), kwargs)
    end

    # If the problem has no free variable, do nothing
    if get_n(solver) == 0
        update!(stats, solver)
        return stats
    end

    _reset_regions!(get_cnt(solver))
    try
        if get_status(solver) == INITIAL
            @notice(get_logger(solver),"This is $(introduce()), running with $(introduce(get_kkt(solver).linear_solver))\n")
            print_init(solver)
            set_status!(solver, @phase_region get_cnt(solver) :initialize_time initialize!(solver))
        else # resolving the problem
            set_status!(solver, reinitialize!(solver))
        end

        while get_status(solver) >= REGULAR
            if get_status(solver) == REGULAR
                set_status!(solver, regular!(solver))
                # A failed regular phase gets the rescue from where it stopped.
                if get_status(solver) in (SEARCH_DIRECTION_BECOMES_TOO_SMALL, DIVERGING_ITERATES) && get_opt(solver).feasibility_fallback
                    get_cnt(solver).restoration_cnt += 1
                    set_status!(solver, @phase_region get_cnt(solver) :restoration_time feasibility_rescue!(solver, get_status(solver); from_entry = false))
                end
            end
            if get_status(solver) == RESTORE
                get_cnt(solver).restoration_cnt += 1
                set_status!(solver, @phase_region get_cnt(solver) :restoration_time restore!(solver))
            end
            if get_status(solver) == ROBUST
                get_cnt(solver).restoration_cnt += 1
                set_status!(solver, @phase_region get_cnt(solver) :restoration_time robust!(solver))
            end
        end
    catch e
        if e isa InvalidNumberException
            if e.callback == :obj
                set_status!(solver, INVALID_NUMBER_OBJECTIVE)
            elseif e.callback == :grad
                set_status!(solver, INVALID_NUMBER_GRADIENT)
            elseif e.callback == :cons
                set_status!(solver, INVALID_NUMBER_CONSTRAINTS)
            elseif e.callback == :jac
                set_status!(solver, INVALID_NUMBER_JACOBIAN)
            elseif e.callback == :hess
                set_status!(solver, INVALID_NUMBER_HESSIAN_LAGRANGIAN)
            else
                set_status!(solver, INVALID_NUMBER_DETECTED)
            end
        elseif e isa NotEnoughDegreesOfFreedomException
            set_status!(solver, NOT_ENOUGH_DEGREES_OF_FREEDOM)
        elseif e isa LinearSolverException
            set_status!(solver, ERROR_IN_STEP_COMPUTATION)
            get_opt(solver).rethrow_error && rethrow(e)
        elseif e isa InterruptException
            set_status!(solver, USER_REQUESTED_STOP)
            get_opt(solver).rethrow_error && rethrow(e)
        else
            set_status!(solver, INTERNAL_ERROR)
            get_opt(solver).rethrow_error && rethrow(e)
        end
    finally
        timer_flush!(get_cnt(solver).timer, get_cnt(solver))
        get_cnt(solver).total_time = _now() - get_cnt(solver).start_time
        if !(get_status(solver) < SOLVE_SUCCEEDED)
            print_summary(solver)
        end
        @notice(get_logger(solver),"$(Base.text_colors[color_status(get_status(solver))])EXIT: $(get_status_output(get_status(solver), get_opt(solver)))$(Base.text_colors[:normal])")
        get_opt(solver).disable_garbage_collector &&
            (GC.enable(true); @warn(get_logger(solver),"Julia garbage collector is turned back on"))
        finalize(get_logger(solver))

        update!(stats,solver)
    end


    return stats
end

color_status(status::Status) =
    status <= SOLVE_SUCCEEDED ? :green :
    status <= SOLVED_TO_ACCEPTABLE_LEVEL ? :blue : :red


function regular!(solver::AbstractMadNLPSolver{T}) where T
    while true
        if (get_cnt(solver).k!=0 && !get_opt(solver).jacobian_constant)
            eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
        end

        cnt = get_cnt(solver)
        status, sc = @phase_region cnt :convergence_time _check_convergence!(solver)
        status === nothing || return status

        # evaluate Hessian
        if (get_cnt(solver).k!=0 && !get_opt(solver).hessian_constant)
            eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))
        end

        @phase_region cnt :barrier_time _update_barrier_parameter!(solver, sc)

        # factorize the KKT system and solve Newton step
        @trace(get_logger(solver),"Computing the Newton step.")
        @phase_region cnt :step_setup_time begin
            set_aug_diagonal!(get_kkt(solver), solver)
            set_aug_rhs!(solver, get_kkt(solver), get_c(solver), get_mu(solver))
            dual_inf_perturbation!(primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), get_mu(solver), get_opt(solver).kappa_d)
        end
        (@phase_region cnt :inertia_time inertia_correction!(get_inertia_corrector(solver), solver)) || return ROBUST

        status = @phase_region cnt :line_search_time _line_search_step!(solver)
        status != LINESEARCH_SUCCEEDED && return status

        @phase_region cnt :update_time _update_iterate!(solver)

        eval_grad_f_wrapper!(solver, get_f(solver),get_x(solver))

        # count consecutive shortened steps outside a watchdog
        if get_opt(solver).watchdog && (wd = watchdog_state(solver)) !== nothing && !wd.in_watchdog
            wd.shortened_iter = get_cnt(solver).l == 1 ? 0 : wd.shortened_iter + 1
        end

        get_cnt(solver).k+=1
        @trace(get_logger(solver),"Proceeding to the next interior point iteration.")
    end
end

# The phases of an iteration of regular!, each timed in its own field of the counters.

# residuals, printing and termination tests; a status to stop with (or nothing) and sc
function _check_convergence!(solver::AbstractMadNLPSolver{T}) where {T}
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver))
    sd = get_sd(get_y(solver), get_zl_r(solver), get_zu_r(solver), T(get_opt(solver).s_max))
    sc = get_sc(get_zl_r(solver), get_zu_r(solver), T(get_opt(solver).s_max))
    set_inf_pr!(solver, get_inf_pr(get_c(solver)))
    set_inf_du!(
        solver, get_inf_du(
            full(get_f(solver)),
            full(get_zl(solver)),
            full(get_zu(solver)),
            get_jacl(solver),
            sd,
        )
    )
    set_inf_compl!(solver, get_inf_compl(solver, sc; mu = zero(T)))

    print_iter(solver)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating termination criteria.")
    !(get_intermediate_callback(solver)(solver, UserCallbackRegular())::Bool) && return (USER_REQUESTED_STOP, sc)
    inf_total = get_inf_total(solver)
    inf_total <= get_opt(solver).tol && return (SOLVE_SUCCEEDED, sc)
    inf_total <= get_opt(solver).acceptable_tol ?
        (
            get_cnt(solver).acceptable_cnt < get_opt(solver).acceptable_iter ?
            get_cnt(solver).acceptable_cnt += 1 : return (SOLVED_TO_ACCEPTABLE_LEVEL, sc)
        ) : (get_cnt(solver).acceptable_cnt = 0)
    # As in Ipopt, the iterates diverge when the primal variables grow past the tolerance.
    # A watchdog trial step may blow up the iterate before the rollback, so the test waits
    # until the watchdog ends.
    !watchdog_active(solver) &&
        norm(variable(get_x(solver)), Inf) > get_opt(solver).diverging_iterates_tol && return (DIVERGING_ITERATES, sc)
    get_cnt(solver).k >= get_opt(solver).max_iter && return (MAXIMUM_ITERATIONS_EXCEEDED, sc)
    _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return (MAXIMUM_WALLTIME_EXCEEDED, sc)
    return (nothing, sc)
end

function _update_barrier_parameter!(solver::AbstractMadNLPSolver{T}, sc) where {T}
    @trace(get_logger(solver), "Updating the barrier parameter.")
    mu_prev = get_mu(solver)
    update_barrier!(get_opt(solver).barrier, solver, sc)
    # The tiny-step flag is about the last step only: clear it whichever barrier rule ran.
    get_cnt(solver).tiny_step = false
    # A change of the barrier parameter keeps a watchdog going, with the reference values
    # re-evaluated at the new μ: the barrier objective and its directional derivative are
    # affine in μ. This deviates from Ipopt, which resets the watchdog here. A later rollback
    # restores the direction computed for the old μ, which need not be a descent direction
    # for the new barrier objective; the filter and θ tests still guard acceptance.
    if watchdog_active(solver) && get_mu(solver) != mu_prev
        update_watchdog_reference!(watchdog_state(solver), get_mu(solver))
    end
    return
end

# the watchdog, the filter line search and the slack reset; the line search status
function _line_search_step!(solver::AbstractMadNLPSolver{T}) where {T}
    # After watchdog_shortened_iter_trigger consecutive shortened steps, the watchdog saves the
    # iterate and takes up to watchdog_trial_iter_max full steps, as in Ipopt.
    if get_opt(solver).watchdog && hasfield(typeof(solver), :watchdog)
        get_watchdog(solver) === nothing && set_watchdog!(solver, WatchdogState(solver))
        wd = get_watchdog(solver)
        if !wd.in_watchdog && wd.shortened_iter >= get_opt(solver).watchdog_shortened_iter_trigger
            save_watchdog_iterate!(solver, wd)
            wd.in_watchdog = true
            wd.trial_iter = 0
            wd.shortened_iter = 0
        end
    end

    @trace(get_logger(solver), "Backtracking line search initiated.")
    status = filter_line_search!(solver)
    if watchdog_active(solver)
        wd = watchdog_state(solver)
        if status == LINESEARCH_SUCCEEDED && get_ftype(solver) != "w"
            # a step accepted relative to the reference ends the watchdog
            wd.in_watchdog = false
        elseif status == LINESEARCH_SUCCEEDED
            # a tentative full step, not acceptable relative to the reference
            wd.trial_iter += 1
            if wd.trial_iter > get_opt(solver).watchdog_trial_iter_max
                # no progress: roll back and take the usual line search from the reference.
                # A second-order correction there solves with the KKT system factorized at
                # the tentative point; the filter still vets any step it produces.
                restore_watchdog_iterate!(solver, wd)
                wd.in_watchdog = false
                status = filter_line_search!(solver)
            end
        else
            # the watchdog failed: roll back and take the usual line search from the reference
            restore_watchdog_iterate!(solver, wd)
            wd.in_watchdog = false
            status = filter_line_search!(solver)
        end
    end
    if status != LINESEARCH_SUCCEEDED
        return status
    end
    # After the line search: the filter holds the trial point before the reset, which only
    # makes it more permissive.
    get_opt(solver).slack_reset && reset_slacks!(solver)
    return LINESEARCH_SUCCEEDED
end

function _update_iterate!(solver::AbstractMadNLPSolver{T}) where {T}
    @trace(get_logger(solver), "Updating primal-dual variables.")
    copyto!(full(get_x(solver)), full(get_x_trial(solver)))
    copyto!(get_c(solver), get_c_trial(solver))
    set_obj_val!(solver, get_obj_val_trial(solver))
    adjust_boundary!(get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), get_mu(solver))

    axpy!(get_alpha(solver), dual(get_d(solver)), get_y(solver))

    get_zl_r(solver) .+= get_alpha_z(solver) .* dual_lb(get_d(solver))
    get_zu_r(solver) .+= get_alpha_z(solver) .* dual_ub(get_d(solver))
    reset_bound_dual!(
        primal(get_zl(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        get_mu(solver), get_opt(solver).kappa_sigma,
    )
    reset_bound_dual!(
        primal(get_zu(solver)),
        primal(get_xu(solver)),
        primal(get_x(solver)),
        get_mu(solver), get_opt(solver).kappa_sigma,
    )
    return
end

function restore!(solver::AbstractMadNLPSolver{T}) where T
    set_del_w!(solver, zero(T))
    # Backup the previous primal iterate
    copyto!(primal(get__w1(solver)), full(get_x(solver)))
    copyto!(dual(get__w1(solver)), get_y(solver))
    copyto!(dual(get__w2(solver)), get_c(solver))

    F = get_F(
        get_c(solver),
        primal(get_f(solver)),
        primal(get_zl(solver)),
        primal(get_zu(solver)),
        get_jacl(solver),
        get_x_lr(solver),
        get_xl_r(solver),
        get_zl_r(solver),
        get_xu_r(solver),
        get_x_ur(solver),
        get_zu_r(solver),
        get_mu(solver),
    )
    set_alpha_z!(solver, zero(T))
    set_ftype!(solver, "R")
    while true
        alpha_max = get_alpha_max(
            primal(get_x(solver)),
            primal(get_xl(solver)),
            primal(get_xu(solver)),
            primal(get_d(solver)),
            get_tau(solver),
        )
        set_alpha!(solver,min(
            alpha_max,
            get_alpha_z(get_zl_r(solver),get_zu_r(solver),dual_lb(get_d(solver)),dual_ub(get_d(solver)),get_tau(solver)),
        ))

        axpy!(get_alpha(solver), primal(get_d(solver)), full(get_x(solver)))
        axpy!(get_alpha(solver), dual(get_d(solver)), get_y(solver))
        get_zl_r(solver) .+= get_alpha(solver) .* dual_lb(get_d(solver))
        get_zu_r(solver) .+= get_alpha(solver) .* dual_ub(get_d(solver))

        eval_cons_wrapper!(solver,get_c(solver),get_x(solver))
        eval_grad_f_wrapper!(solver,get_f(solver),get_x(solver))
        set_obj_val!(solver, eval_f_wrapper(solver,get_x(solver)))

        !get_opt(solver).jacobian_constant && eval_jac_wrapper!(solver,get_kkt(solver),get_x(solver))
        jtprod!(get_jacl(solver),get_kkt(solver),get_y(solver))

        F_trial = get_F(
            get_c(solver),
            primal(get_f(solver)),
            primal(get_zl(solver)),
            primal(get_zu(solver)),
            get_jacl(solver),
            get_x_lr(solver),
            get_xl_r(solver),
            get_zl_r(solver),
            get_xu_r(solver),
            get_x_ur(solver),
            get_zu_r(solver),
            get_mu(solver),
        )
        # a trial point whose error is not finite (an evaluation at it failed) falls back too
        if !(F_trial <= get_opt(solver).soft_resto_pderror_reduction_factor * F)
            copyto!(primal(get_x(solver)), primal(get__w1(solver)))
            copyto!(get_y(solver), dual(get__w1(solver)))
            copyto!(get_c(solver), dual(get__w2(solver))) # restore the previous primal iterate
            return ROBUST
        end

        adjust_boundary!(get_x_lr(solver),get_xl_r(solver),get_x_ur(solver),get_xu_r(solver),get_mu(solver))

        F = F_trial

        theta = get_theta(get_c(solver))
        varphi= get_varphi(get_obj_val(solver),get_x_lr(solver),get_xl_r(solver),get_xu_r(solver),get_x_ur(solver),get_mu(solver))

        get_cnt(solver).k+=1
        !(get_intermediate_callback(solver)(solver, UserCallbackRestore()) :: Bool) && return USER_REQUESTED_STOP

        is_filter_acceptable(get_filter(solver),theta,varphi) ? (return REGULAR) : (get_cnt(solver).t+=1)
        get_cnt(solver).k>=get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
        _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED


        sd = get_sd(get_y(solver),get_zl_r(solver),get_zu_r(solver),get_opt(solver).s_max)
        sc = get_sc(get_zl_r(solver),get_zu_r(solver),get_opt(solver).s_max)
        set_inf_pr!(solver, get_inf_pr(get_c(solver)))
        set_inf_du!(solver, get_inf_du(
            primal(get_f(solver)),
            primal(get_zl(solver)),
            primal(get_zu(solver)),
            get_jacl(solver),
            sd,
        ))

        set_inf_compl!(solver, get_inf_compl(get_x_lr(solver),get_xl_r(solver),get_zl_r(solver),get_xu_r(solver),get_x_ur(solver),get_zu_r(solver),zero(T),sc))
        set_inf_compl_mu!(solver, get_inf_compl(get_x_lr(solver),get_xl_r(solver),get_zl_r(solver),get_xu_r(solver),get_x_ur(solver),get_zu_r(solver),get_mu(solver),sc))
        print_iter(solver)

        !get_opt(solver).hessian_constant && eval_lag_hess_wrapper!(solver,get_kkt(solver),get_x(solver),get_y(solver))
        set_aug_diagonal!(get_kkt(solver),solver)
        set_aug_rhs!(solver, get_kkt(solver), get_c(solver), get_mu(solver))

        dual_inf_perturbation!(primal(get_p(solver)),get_ind_llb(solver),get_ind_uub(solver),get_mu(solver),get_opt(solver).kappa_d)
        factorize_wrapper!(solver)
        # a failed refinement or a non-finite step (a failed Cholesky factorization of a nonconvex
        # problem) goes to the robust restoration phase
        solve_refine_wrapper!(
            get_d(solver), solver, get_p(solver), get__w4(solver)
        ) && all(isfinite, full(get_d(solver))) || return ROBUST

        set_ftype!(solver, "f")
    end
end

# Largest number of times one solve returns from a restoration phase that converged at a
# feasible point; after that, such a phase ends the solve as infeasible.
const MAX_FEASIBLE_RETURNS = 5

function return_to_regular!(solver::AbstractMadNLPSolver{T}) where {T}
    @trace(get_logger(solver), "Going back to the regular phase.")
    set_initial_rhs!(solver, get_kkt(solver))
    initialize!(get_kkt(solver))

    factorize_wrapper!(solver)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver)
    )
    ny = norm(dual(get_d(solver)), Inf)
    if !is_solved || !isfinite(ny) || ny > get_opt(solver).constr_mult_init_max
        fill!(get_y(solver), zero(T))
    else
        copyto!(get_y(solver), dual(get_d(solver)))
    end

    get_cnt(solver).k += 1
    get_cnt(solver).t += 1
    return
end

function robust!(solver::AbstractMadNLPSolver{T}) where T
    # The watchdog belongs to the regular phase. Restoration entered from a tentative point
    # starts from the reference instead.
    if (wd = watchdog_state(solver)) !== nothing
        wd.in_watchdog && restore_watchdog_iterate!(solver, wd)
        wd.in_watchdog = false
        wd.shortened_iter = 0
        wd.trial_iter = 0
    end
    status = robust_phase!(solver)
    get_opt(solver).feasibility_fallback || return status
    status in (RESTORATION_FAILED, SEARCH_DIRECTION_BECOMES_TOO_SMALL, INFEASIBLE_PROBLEM_DETECTED) || return status
    RR::RobustRestorer = get_RR(solver)
    status == INFEASIBLE_PROBLEM_DETECTED && (RR.infeasible_seen = true)
    return restoration_verdict(RR, feasibility_rescue!(solver, status; from_entry = true))
end

function robust_phase!(solver::AbstractMadNLPSolver{T}) where {T}
    initialize_robust_restorer!(solver)
    RR = get_RR(solver)
    while true
        if !get_opt(solver).jacobian_constant
            eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
        end
        jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver))

        # evaluate termination criteria
        @trace(get_logger(solver),"Evaluating restoration phase termination criteria.")
        sd = get_sd(get_y(solver),get_zl_r(solver),get_zu_r(solver),get_opt(solver).s_max)
        sc = get_sc(get_zl_r(solver),get_zu_r(solver),get_opt(solver).s_max)
        set_inf_pr!(solver, get_inf_pr(get_c(solver)))
        set_inf_du!(solver, get_inf_du(
            primal(get_f(solver)),
            primal(get_zl(solver)),
            primal(get_zu(solver)),
            get_jacl(solver),
            sd,
        ))
        set_inf_compl!(solver, get_inf_compl(get_x_lr(solver),get_xl_r(solver),get_zl_r(solver),get_xu_r(solver),get_x_ur(solver),get_zu_r(solver),zero(T),sc))

        # Robust restoration phase error
        RR.inf_pr_R = get_inf_pr_R(get_c(solver),RR.pp,RR.nn)
        RR.inf_du_R = get_inf_du_R(RR.f_R,get_y(solver),primal(get_zl(solver)),primal(get_zu(solver)),get_jacl(solver),RR.zp,RR.zn,get_opt(solver).rho,sd)
        RR.inf_compl_R = get_inf_compl_R(
            get_x_lr(solver),get_xl_r(solver),get_zl_r(solver),get_xu_r(solver),get_x_ur(solver),get_zu_r(solver),RR.pp,RR.zp,RR.nn,RR.zn,zero(T),sc)

        print_iter(solver;is_resto=true)
        !(get_intermediate_callback(solver)(solver, UserCallbackRobust()) :: Bool) && return USER_REQUESTED_STOP

        if max(RR.inf_pr_R, RR.inf_du_R, RR.inf_compl_R) <= get_opt(solver).tol
            # A feasible point is not evidence of infeasibility: the regular phase takes over,
            # with a filter that no longer blocks the point.
            if get_inf_pr(get_c(solver)) <= get_opt(solver).tol && RR.n_feasible_returns < MAX_FEASIBLE_RETURNS
                RR.n_feasible_returns += 1
                empty!(get_filter(solver))
                push!(get_filter(solver), (get_theta_max(solver), -T(Inf)))
                set_obj_val!(solver, eval_f_wrapper(solver, get_x(solver)))
                eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
                return_to_regular!(solver)
                return REGULAR
            end
            return INFEASIBLE_PROBLEM_DETECTED
        end
        get_cnt(solver).k>=get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
        _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED

        # update the barrier parameter
        @trace(get_logger(solver),"Updating restoration phase barrier parameter.")
        _update_monotone_RR!(get_opt(solver).barrier, solver, sc)

        # compute the Newton step
        if !get_opt(solver).hessian_constant
            eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver); is_resto=true)
        end

        # solve the restoration phase primal-dual system with inertia correction
        @trace(get_logger(solver),"Solving restoration phase primal-dual system.")
        set_aug_RR!(get_kkt(solver), solver, RR)
        set_aug_rhs_RR!(solver, get_kkt(solver), RR, get_opt(solver).rho)
        ic = get_inertia_corrector(solver)
        _set_restoration!(ic, true)
        ok_rr = inertia_correction!(ic, solver)
        _set_restoration!(ic, false)
        ok_rr || return RESTORATION_FAILED
        finish_aug_solve_RR!(
            RR.dpp,RR.dnn,RR.dzp,RR.dzn,get_y(solver),dual(get_d(solver)),
            RR.pp,RR.nn,RR.zp,RR.zn,RR.mu_R,get_opt(solver).rho
        )

        # filter start
        @trace(get_logger(solver),"Backtracking line search initiated.")
        status = filter_line_search_RR!(solver)
        if status != LINESEARCH_SUCCEEDED
            return status
        end

        @trace(get_logger(solver),"Updating primal-dual variables.")
        copyto!(full(get_x(solver)), full(get_x_trial(solver)))
        copyto!(get_c(solver), get_c_trial(solver))
        copyto!(RR.pp, RR.pp_trial)
        copyto!(RR.nn, RR.nn_trial)

        RR.obj_val_R=RR.obj_val_R_trial
        set_f_RR!(solver,RR)

        axpy!(get_alpha(solver), dual(get_d(solver)), get_y(solver))
        axpy!(get_alpha_z(solver), RR.dzp,RR.zp)
        axpy!(get_alpha_z(solver), RR.dzn,RR.zn)

        get_zl_r(solver) .+= get_alpha_z(solver) .* dual_lb(get_d(solver))
        get_zu_r(solver) .+= get_alpha_z(solver) .* dual_ub(get_d(solver))

        reset_bound_dual!(
            primal(get_zl(solver)),
            primal(get_x(solver)),
            primal(get_xl(solver)),
            RR.mu_R, get_opt(solver).kappa_sigma,
        )
        reset_bound_dual!(
            primal(get_zu(solver)),
            primal(get_xu(solver)),
            primal(get_x(solver)),
            RR.mu_R, get_opt(solver).kappa_sigma,
        )
        reset_bound_dual!(RR.zp,RR.pp,RR.mu_R,get_opt(solver).kappa_sigma)
        reset_bound_dual!(RR.zn,RR.nn,RR.mu_R,get_opt(solver).kappa_sigma)

        adjust_boundary!(get_x_lr(solver),get_xl_r(solver),get_x_ur(solver),get_xu_r(solver),get_mu(solver))

        # check if going back to regular phase
        @trace(get_logger(solver),"Checking if going back to regular phase.")
        set_obj_val!(solver, eval_f_wrapper(solver, get_x(solver)))
        eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
        theta = get_theta(get_c(solver))
        varphi= get_varphi(get_obj_val(solver),get_x_lr(solver),get_xl_r(solver),get_xu_r(solver),get_x_ur(solver),get_mu(solver))

        if is_filter_acceptable(get_filter(solver),theta,varphi) &&
            theta <= get_opt(solver).required_infeasibility_reduction * RR.theta_ref

            return_to_regular!(solver)
            return REGULAR
        end

        get_cnt(solver).k>=get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
        _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED

        @trace(get_logger(solver),"Proceeding to the next restoration phase iteration.")
        get_cnt(solver).k+=1
        get_cnt(solver).t+=1
    end
end

function second_order_correction(solver::AbstractMadNLPSolver,alpha_max,theta,varphi,
                                 theta_trial,varphi_d,switching_condition::Bool)
    @trace(get_logger(solver),"Second-order correction started.")

    # The correction step is solved into _w1; c_soc lives in _w2, which the solve does not overwrite.
    wx = primal(get__w1(solver))
    c_soc = dual(get__w2(solver))
    copyto!(c_soc, get_c_trial(solver))
    axpy!(alpha_max, get_c(solver), c_soc)

    theta_soc_old = theta_trial
    for p=1:get_opt(solver).max_soc
        # compute second order correction
        set_aug_rhs!(solver, get_kkt(solver), c_soc, get_mu(solver))
        dual_inf_perturbation!(
            primal(get_p(solver)),
            get_ind_llb(solver),get_ind_uub(solver),get_mu(solver),get_opt(solver).kappa_d,
        )
        solve_refine_wrapper!(
            get__w1(solver), solver, get_p(solver), get__w4(solver)
        )
        alpha_soc = get_alpha_max(
            primal(get_x(solver)),
            primal(get_xl(solver)),
            primal(get_xu(solver)),
            wx,get_tau(solver)
        )

        copyto!(primal(get_x_trial(solver)), primal(get_x(solver)))
        axpy!(alpha_soc, wx, primal(get_x_trial(solver)))
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver))
        set_obj_val_trial!(solver, eval_f_wrapper(solver, get_x_trial(solver)))

        theta_soc = get_theta(get_c_trial(solver))
        varphi_soc= get_varphi(get_obj_val_trial(solver),get_x_trial_lr(solver),get_xl_r(solver),get_xu_r(solver),get_x_trial_ur(solver),get_mu(solver))

        !is_filter_acceptable(get_filter(solver),theta_soc,varphi_soc) && break

        if theta <=get_theta_min(solver) && switching_condition
            # Case I
            if is_armijo(varphi_soc,varphi,get_opt(solver).eta_phi,get_alpha(solver),varphi_d)
                @trace(get_logger(solver),"Step in second order correction accepted by armijo condition.")
                set_ftype!(solver, "F")
                set_alpha!(solver, alpha_soc)
                return true
            end
        else
            # Case II
            if is_sufficient_progress(theta_soc,theta,get_opt(solver).gamma_theta,varphi_soc,varphi,get_opt(solver).gamma_phi,has_constraints(solver))
                @trace(get_logger(solver),"Step in second order correction accepted by sufficient progress.")
                set_ftype!(solver, "H")
                set_alpha!(solver, alpha_soc)
                return true
            end
        end

        theta_soc>get_opt(solver).kappa_soc*theta_soc_old && break
        theta_soc_old = theta_soc
        # c_soc <- alpha_soc * c_soc + c(x_soc), as in Ipopt
        c_soc .= alpha_soc .* c_soc .+ get_c_trial(solver)
    end
    @trace(get_logger(solver),"Second-order correction terminated.")

    return false
end


# Consecutive iterations that need δ_c before the Jacobian is taken as degenerate (Ipopt's
# degen_iters_max). The determination then holds for the rest of the solver's life, as in Ipopt
# within one solve.
const DEGEN_ITERS_MAX = 3

# A solve with δ_c alone is kept only if iterative refinement reached its target accuracy
# (richardson_tol). The weaker acceptable level is left to the joint δ_w + δ_c schedule.
function accurate_solve(solver::AbstractMadNLPSolver{T}) where {T}
    iterator = get_iterator(solver)
    iterator isa RichardsonIterator || return true
    d, p, w = get_d(solver), get_p(solver), get__w3(solver)
    copyto!(full(w), full(p))
    mul!(w, get_kkt(solver), d, -one(T), one(T))
    norm_p = norm(full(p), Inf)
    norm_p == zero(T) && return true
    ratio = norm(full(w), Inf) / (min(norm(full(d), Inf), T(1.0e6) * norm_p) + norm_p)
    return ratio < iterator.opt.richardson_tol
end

# factorized: the matrix at δ_w = δ_c = 0 is already factorized (by a caller that read its inertia),
# so the first factorization is skipped
function inertia_correction!(
    inertia_corrector::InertiaBased,
    solver::AbstractMadNLPSolver{T};
    factorized::Bool = false,
) where {T}

    del_w_prev = zero(T)
    del_c_prev = zero(T)
    set_del_w!(solver, zero(T))
    set_del_c!(solver, zero(T))
    dc = get_opt(solver).jacobian_regularization_value * get_mu(solver)^(get_opt(solver).jacobian_regularization_exponent)
    started_dw = false

    @trace(get_logger(solver),"Inertia-based regularization started.")

    # Proactive dual regularization once the Jacobian is determined degenerate: apply delta_c from
    # the first factorization WITHOUT perturbing the Hessian (Ipopt IpPDPerturbationHandler).
    if inertia_corrector.jac_degenerate
        set_del_c!(solver, dc)
        regularize_diagonal!(get_kkt(solver), zero(T), get_del_c(solver) - del_c_prev)
        del_c_prev = get_del_c(solver)
    end

    (factorized && !inertia_corrector.jac_degenerate) || factorize_wrapper!(solver)
    num_pos,num_zero,num_neg = inertia(get_kkt(solver).linear_solver)

    inertia_ok = is_inertia_correct(get_kkt(solver), num_pos, num_zero, num_neg)
    solve_status = if inertia_ok
        # Try a backsolve. If the factorization has failed, solve_refine_wrapper returns false.
        solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver))
    else
        false
    end
    # Before the Hessian is perturbed, the KKT system may refactorize its matrix with a larger shift
    # (SparseCondensedKKTSystem: a larger equality shift), which makes the condensed matrix better
    # conditioned. This follows a factorization of the wrong inertia, and with
    # equality_shift_retry_on_refinement also one of the right inertia on which the refinement failed.
    # The retried factorization is further from the unshifted system the refinement targets, so the
    # refinement contracts more slowly and gets equality_shift_retry_refinement times the steps.
    while !solve_status && (!inertia_ok || get_opt(solver).equality_shift_retry_on_refinement) &&
            inertia_retry!(get_kkt(solver), get_cnt(solver).k, get_inf_pr(solver), get_opt(solver).tol)
        factorize_wrapper!(solver)
        num_pos,num_zero,num_neg = inertia(get_kkt(solver).linear_solver)
        inertia_ok = is_inertia_correct(get_kkt(solver), num_pos, num_zero, num_neg)
        solve_status = if inertia_ok
            solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver); max_iter_factor = get_opt(solver).equality_shift_retry_refinement)
        else
            false
        end
    end
    # δ_c alone must give an accurate solve; otherwise the joint schedule takes over
    if solve_status && get_del_c(solver) != zero(T) && !started_dw
        solve_status = accurate_solve(solver)
    end

    while !solve_status
        @debug(get_logger(solver),"Primal-dual perturbed.")

        regularize_dual = should_regularize_dual(get_kkt(solver), num_pos, num_zero, num_neg)
        # The dual block alone is singular when the primal block has its full positive inertia
        # and zero eigenvalues remain. A failed Cholesky-type factorization also reports zero
        # eigenvalues, but not with the primal inertia intact, so it takes the joint schedule.
        n_primal, n_dual = block_structure(get_kkt(solver))
        dual_singular = num_zero != 0 && n_dual > 0 && num_pos == n_primal
        if dual_singular && regularize_dual && get_del_c(solver) == zero(T)
            # Singular system (rank-deficient Jacobian): regularize the dual block only; do NOT
            # perturb the Hessian (matches Ipopt's separate delta_c path).
            set_del_c!(solver, dc)
        else
            # KKT systems that always want δ_c with a perturbation (condensed, Schur) keep it.
            regularize_dual && set_del_c!(solver, dc)
            # Wrong inertia (Hessian), or delta_c alone was insufficient: advance the delta_w schedule.
            if !started_dw
                set_del_w!(
                    solver, get_del_w_last(solver) == zero(T) ? get_opt(solver).first_hessian_perturbation :
                        max(get_opt(solver).min_hessian_perturbation, get_opt(solver).perturb_dec_fact * get_del_w_last(solver))
                )
                started_dw = true
            else
                set_del_w!(solver, get_del_w(solver) * (get_del_w_last(solver) == zero(T) ? get_opt(solver).perturb_inc_fact_first : get_opt(solver).perturb_inc_fact))
                if get_del_w(solver) > get_opt(solver).max_hessian_perturbation
                    get_cnt(solver).k += 1
                    @debug(get_logger(solver), "Primal regularization is too big. Switching to restoration phase.")
                    return false
                end
            end
        end
        regularize_diagonal!(get_kkt(solver), get_del_w(solver) - del_w_prev, get_del_c(solver) - del_c_prev)
        del_w_prev = get_del_w(solver)
        del_c_prev = get_del_c(solver)

        factorize_wrapper!(solver)
        num_pos,num_zero,num_neg = inertia(get_kkt(solver).linear_solver)

        solve_status = if is_inertia_correct(get_kkt(solver), num_pos, num_zero, num_neg)
            solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver))
        else
            false
        end
        if solve_status && get_del_c(solver) != zero(T) && !started_dw
            solve_status = accurate_solve(solver)
        end
    end
    # The Jacobian counts as degenerate in this iteration when δ_c alone was enough.
    needed_dc = get_del_c(solver) != zero(T) && !started_dw

    # Update the Jacobian-degeneracy determination (Ipopt degen_iters_max = 3).
    if needed_dc
        inertia_corrector.degen_iters += 1
        inertia_corrector.degen_iters >= DEGEN_ITERS_MAX && (inertia_corrector.jac_degenerate = true)
    else
        inertia_corrector.degen_iters = 0
    end

    get_del_w(solver) != 0 && (set_del_w_last!(solver, get_del_w(solver)))
    return true
end

const NPC_CG_TOL = 1.0e-10

# whether the step being computed is the restoration phase's (InertiaNegativeCurvature skips its
# curvature step there unless npc_in_restoration)
_set_restoration!(ic, flag) = nothing
_set_restoration!(ic::InertiaNegativeCurvature, flag) = (ic.in_restoration = flag; nothing)
# a direction counts as negative curvature only when pᵀ K p ≤ -τ pᵀ M p (option npc_curvature_tol),
# M the regularized (preconditioner) matrix; weaker nonpositive curvature keeps the regularized step

function inertia_correction!(ic::InertiaNegativeCurvature, solver::AbstractMadNLPSolver{T}) where {T}
    kkt = get_kkt(solver)
    ic.ldl && kkt isa SparseCondensedKKTSystem && return _npc_ldl!(ic, solver, kkt)
    ok = inertia_correction!(ic.base, solver)
    (ok && kkt isa SparseCondensedKKTSystem && get_del_w(solver) > zero(T)) || return ok
    get_mu(solver) < get_opt(solver).npc_mu_min && return ok
    ic.in_restoration && !get_opt(solver).npc_in_restoration && return ok
    ic.composite && return _npc_composite!(ic, solver, kkt)

    # the regularized factorization stays as the preconditioner; the matrix goes back to δ_w = 0
    del_w = get_del_w(solver)
    Kreg = copy(kkt.aug_com)        # the regularized matrix M, for the curvature test
    regularize_diagonal!(kkt, -del_w, zero(T))
    build_kkt!(kkt)
    K = kkt.aug_com
    uplo = istril(K) ? :L : :U
    n = size(K, 1)
    d, p = get_d(solver), get_p(solver)
    dx_reg_norm = norm(view(full(d), 1:n))

    status = Ref(:fallback)
    copyto!(full(d), full(p))
    MadCore.solve_kkt_with!(kkt, d, function (wx)
        b = copy(wx)
        x, r, z, q = zero(b), copy(b), copy(b), similar(b)
        solve_linear_system!(kkt.linear_solver, z)
        dir = copy(z)
        rz = dot(r, z)
        nb = norm(b)
        for k in 1:get_opt(solver).npc_cg_max_iter
            ic.cg_iters += 1
            mul!(q, Symmetric(K, uplo), dir)
            κ = dot(dir, q)
            if κ <= eps(T) * dot(dir, dir)
                # weak nonpositive curvature: keep the regularized step
                mul!(r, Symmetric(Kreg, uplo), dir)
                pMp = dot(dir, r)
                κ <= -get_opt(solver).npc_curvature_tol * pMp || return wx
                # clearly negative curvature: the direction, a descent direction for
                # q(dx) = ½ dxᵀ K dx - bᵀ dx, with the length that minimizes the regularized model
                # ½ α² pᵀMp - α |bᵀp| along it (the curvature the regularized step would use). A
                # direction nearly orthogonal to b, whose minimizer is tiny, takes the length of
                # the regularized step instead, to leave the saddle region.
                bp = dot(dir, b)
                s = bp >= zero(T) ? one(T) : -one(T)
                len = abs(bp) / pMp * norm(dir)
                len < get_opt(solver).npc_min_length_fraction * dx_reg_norm && (len = dx_reg_norm)
                wx .= (s * len / norm(dir)) .* dir
                status[] = :npc
                return wx
            end
            α = rz / κ
            x .+= α .* dir
            r .-= α .* q
            if norm(r) <= NPC_CG_TOL * nb
                wx .= x
                status[] = :newton
                return wx
            end
            copyto!(z, r)
            solve_linear_system!(kkt.linear_solver, z)
            rz_new = dot(r, z)
            dir .= z .+ (rz_new / rz) .* dir
            rz = rz_new
        end
        return wx    # not used: the regularized step is restored below
    end)
    if status[] === :fallback
        # restore the regularized matrix and step
        regularize_diagonal!(kkt, del_w, zero(T))
        build_kkt!(kkt)
        solve_refine_wrapper!(d, solver, p, get__w4(solver))
        ic.fallback_steps += 1
    elseif status[] === :npc
        ic.npc_steps += 1
        if !ic.dual_step
            # primal only: the slacks of the inequality rows follow J dx, the multipliers stay
            dx = view(full(d), 1:n)
            mul!(kkt.buffer2, kkt.jt_csc', dx)
            ns = length(kkt.ind_ineq)
            view(full(d), (n + 1):(n + ns)) .= view(kkt.buffer2, kkt.ind_ineq)
            fill!(dual(d), zero(T))
            fill!(dual_lb(d), zero(T))
            fill!(dual_ub(d), zero(T))
        end
        @debug(get_logger(solver), "Negative curvature step.")
    else
        ic.newton_steps += 1
    end
    return true
end

# CG on the unregularized condensed matrix K from rhs b, preconditioned by the regularized
# factorization: (:npc, p) for a direction with pᵀKp ≤ -τ pᵀMp, (:newton, x) when
# CG converges, (:fallback, nothing) otherwise (weak nonpositive curvature, or no convergence).
function _npc_cg(ic, K, Kreg, uplo, ls, b::AbstractVector{T}, τ, itmax) where {T}
    x, r, z, q = zero(b), copy(b), copy(b), similar(b)
    solve_linear_system!(ls, z)
    dir = copy(z)
    rz = dot(r, z)
    nb = norm(b)
    for _ in 1:itmax
        ic.cg_iters += 1
        mul!(q, Symmetric(K, uplo), dir)
        κ = dot(dir, q)
        if κ <= eps(T) * dot(dir, dir)
            mul!(r, Symmetric(Kreg, uplo), dir)
            return κ <= -τ * dot(dir, r) ? (:npc, dir) : (:fallback, nothing)
        end
        α = rz / κ
        x .+= α .* dir
        r .-= α .* q
        norm(r) <= NPC_CG_TOL * nb && return (:newton, x)
        copyto!(z, r)
        solve_linear_system!(ls, z)
        rz_new = dot(r, z)
        dir .= z .+ (rz_new / rz) .* dir
        rz = rz_new
    end
    return (:fallback, nothing)
end

# v ← v - J_eqᵀ (J_eq J_eqᵀ + εI)⁻¹ J_eq v, by CG on J_eq J_eqᵀ + εI
function _project_eq!(v::AbstractVector{T}, kkt) where {T}
    ieq = kkt.ind_eq
    isempty(ieq) && return v
    Jt = kkt.jt_csc
    m = size(Jt, 2)
    full_m = zeros(T, m)
    Jv() = (mul!(full_m, Jt', v); full_m[ieq])
    Jty(y) = (fill!(full_m, zero(T)); full_m[ieq] .= y; Jt * full_m)
    G(y) = (fill!(full_m, zero(T)); full_m[ieq] .= y; t = Jt * full_m; mul!(full_m, Jt', t); full_m[ieq] .+ T(1e-12) .* y)
    rhs = Jv()
    y = zero(rhs); r = copy(rhs); dir = copy(r); rr = dot(r, r)
    nr = sqrt(rr)
    for _ in 1:500
        sqrt(rr) <= 1e-12 * max(nr, eps(T)) && break
        q = G(dir)
        α = rr / dot(dir, q)
        y .+= α .* dir
        r .-= α .* q
        rr_new = dot(r, r)
        dir .= r .+ (rr_new / rr) .* dir
        rr = rr_new
    end
    v .-= Jty(y)
    return v
end

# d = d_reg + τ Z p (see InertiaNegativeCurvatureComposite)
function _npc_composite!(ic, solver::AbstractMadNLPSolver{T}, kkt) where {T}
    del_w = get_del_w(solver)
    d, p = get_d(solver), get_p(solver)
    n = size(kkt.aug_com, 1)
    dreg = copy(full(d))
    Kreg = copy(kkt.aug_com)
    regularize_diagonal!(kkt, -del_w, zero(T))
    build_kkt!(kkt)
    K = kkt.aug_com
    uplo = istril(K) ? :L : :U
    # the condensed right-hand side b of the unregularized system
    w = get__w3(solver)
    copyto!(full(w), full(p))
    bref = Ref{Any}(nothing)
    MadCore.solve_kkt_with!(kkt, w, wx -> (bref[] = copy(wx); wx))
    b = bref[]
    opt = get_opt(solver)
    status, dir = _npc_cg(ic, K, Kreg, uplo, kkt.linear_solver, b, opt.npc_curvature_tol, opt.npc_cg_max_iter)
    restore() = (regularize_diagonal!(kkt, del_w, zero(T)); build_kkt!(kkt))
    if status !== :npc
        restore(); ic.fallback_steps += 1
        return true
    end
    v = _project_eq!(copy(dir), kkt)
    Kv = similar(v); Mv = similar(v)
    mul!(Kv, Symmetric(K, uplo), v); mul!(Mv, Symmetric(Kreg, uplo), v)
    vMv = dot(v, Mv)
    if !(dot(v, Kv) <= -opt.npc_curvature_tol * vMv)    # no clear negative curvature left in the null space
        restore(); ic.fallback_steps += 1
        return true
    end
    dxreg = view(dreg, 1:n)
    g = similar(v); mul!(g, Symmetric(K, uplo), dxreg); g .-= b      # model gradient at d_reg
    gv = dot(g, v)
    gv > zero(T) && (v .*= -one(T); gv = -gv)
    len = abs(gv) / vMv * norm(v)
    dx_reg_norm = norm(dxreg)
    len < opt.npc_min_length_fraction * dx_reg_norm && (len = dx_reg_norm)
    v .*= len / norm(v)
    copyto!(full(d), dreg)
    view(full(d), 1:n) .+= v
    mul!(kkt.buffer2, kkt.jt_csc', v)
    ns = length(kkt.ind_ineq)
    view(full(d), (n + 1):(n + ns)) .+= view(kkt.buffer2, kkt.ind_ineq)
    restore()
    ic.npc_steps += 1
    return true
end

# Truncated preconditioned CG (Steihaug–Toint) on K x = b with M = L|D|Lᵀ, in ‖x‖_M ≤ Δ. Returns
# (x, :newton | :npc | :boundary | :maxiter). The M-norms follow the usual recurrences.
function _steihaug(K, uplo, ls, b::AbstractVector{T}, radius_factor, itmax, tol, ic = nothing; Δabs = NaN) where {T}
    x = zero(b); r = copy(b); z = copy(b)
    MadCore.solve_abs_linear_system!(ls, z)
    p = copy(z); q = similar(b)
    rz = dot(r, z)
    rz <= zero(T) && return (x, :maxiter)
    Δ2 = isnan(Δabs) ? (radius_factor^2) * rz : T(Δabs)^2   # Δ = radius_factor ‖M⁻¹b‖_M, ‖M⁻¹b‖²_M = bᵀM⁻¹b
    xMx, xMp, pMp = zero(T), zero(T), rz
    nb = norm(b)
    tob(x, p, xMx, xMp, pMp) = (τ = (-xMp + sqrt(max(xMp^2 + pMp * (Δ2 - xMx), zero(T)))) / pMp; x .+= τ .* p; ic === nothing || (ic.last_norm = sqrt(Δ2)); x)
    for _ in 1:itmax
        ic === nothing || (ic.cg_iters += 1)
        mul!(q, Symmetric(K, uplo), p)
        κ = dot(p, q)
        κ <= zero(T) && return (tob(x, p, xMx, xMp, pMp), :npc)
        α = rz / κ
        xMx_new = xMx + 2α * xMp + α^2 * pMp
        xMx_new >= Δ2 && return (tob(x, p, xMx, xMp, pMp), :boundary)
        x .+= α .* p
        r .-= α .* q
        xMx = xMx_new
        ic === nothing || (ic.last_norm = sqrt(xMx))
        norm(r) <= tol * nb && return (x, :newton)
        copyto!(z, r)
        MadCore.solve_abs_linear_system!(ls, z)
        rz_new = dot(r, z)
        β = rz_new / rz
        xMp = β * (xMp + α * pMp)
        pMp = rz_new + β^2 * pMp
        p .= z .+ β .* p
        rz = rz_new
    end
    return (x, :maxiter)
end

# The eigendecomposition of a symmetric tridiagonal matrix, robust to poor scaling: scaled to unit
# max-norm, LAPACK's stegr, and the dense symmetric solver if stegr fails. nothing for non-finite input.
function _safe_tridiag_eigen(dg::AbstractVector{T}, od::AbstractVector{T}) where {T}
    (all(isfinite, dg) && all(isfinite, od)) || return nothing
    sc = max(maximum(abs, dg; init = zero(T)), maximum(abs, od; init = zero(T)))
    sc > zero(T) || (sc = one(T))
    F = try
        eigen(SymTridiagonal(dg ./ sc, od ./ sc))
    catch
        k = length(dg); A = zeros(T, k, k)
        for i in 1:k; A[i, i] = dg[i] / sc; i < k && (A[i+1, i] = A[i, i+1] = od[i] / sc); end
        eigen(Symmetric(A))
    end
    return (F.values .* sc, F.vectors)
end

# min ½ hᵀ T h + β hᵀ e₁ subject to ‖h‖ ≤ Δ for a symmetric tridiagonal T (Moré–Sorensen on its
# eigendecomposition, with the hard case). Returns (h, on_boundary).
function _tr_tridiag(dg::Vector{T}, od::Vector{T}, β, Δ) where {T}
    k = length(dg)
    E = _safe_tridiag_eigen(dg, od[1:k-1])
    E === nothing && return (zeros(T, k), false)
    λs, V = E
    c = β .* V[1, :]
    hnorm(λ) = sqrt(sum((c[i] / (λs[i] + λ))^2 for i in 1:k))
    if λs[1] > zero(T) && hnorm(zero(T)) <= Δ
        return (-(V * (c ./ λs)), false)
    end
    lo = max(zero(T), -λs[1])
    hard = abs(c[1]) <= sqrt(eps(T)) * norm(c)
    if hard
        # the hard case: ‖h(-λ₁)‖ without the first component below Δ; fill up along v₁
        hr = zeros(T, k)
        for i in 2:k
            λs[i] + lo > eps(T) && (hr .-= (c[i] / (λs[i] + lo)) .* V[:, i])
        end
        nr = norm(hr)
        if nr <= Δ
            τ = sqrt(max(Δ^2 - nr^2, zero(T)))
            return (hr .+ τ .* V[:, 1], true)
        end
    end
    a = lo + sqrt(eps(T)) * max(one(T), abs(lo)); b = lo + norm(c) / Δ + one(T)
    while hnorm(b) > Δ; b *= 2; end
    for _ in 1:100                        # bisection on ‖h(λ)‖ = Δ, monotone in λ > -λ₁
        m = (a + b) / 2
        hnorm(m) > Δ ? (a = m) : (b = m)
        b - a <= 1e-12 * max(one(T), b) && break
    end
    λ = b
    return (-(V * (c ./ (λs .+ λ))), true)
end

# GLTR: preconditioned Lanczos on K with M = L|D|Lᵀ from g₀ = -b, the trust-region subproblem
# ‖x‖_M ≤ Δ = radius_factor ‖M⁻¹b‖_M solved in the Krylov space at every step; stops when the
# subproblem's gradient norm γₖ₊₁ |hₖ| falls below tol ‖b‖_{M⁻¹} or after itmax steps.
# Returns (x, :newton | :npc | :boundary | :maxiter): :newton for an interior solution with K
# positive definite on the space, :npc / :boundary for a boundary solution with / without negative
# curvature in the space.
function _gltr(K, uplo, ls, b::AbstractVector{T}, radius_factor, itmax, tol, ic = nothing; Δabs = NaN) where {T}
    n = length(b)
    g0 = -b
    y = copy(g0); MadCore.solve_abs_linear_system!(ls, y)
    γ0 = sqrt(max(dot(g0, y), zero(T)))
    γ0 <= zero(T) && return (zero(b), :newton)
    Δ = isnan(Δabs) ? radius_factor * γ0 : T(Δabs)
    Q = Vector{Vector{T}}()                # M-orthonormal Lanczos vectors
    wprev = zero(b); w = g0 ./ γ0; q = y ./ γ0
    dg = T[]; od = T[]; γprev = zero(T)
    h = T[]; onb = false
    u = similar(b)
    for k in 1:itmax
        ic === nothing || (ic.cg_iters += 1)
        push!(Q, copy(q))
        mul!(u, Symmetric(K, uplo), q)
        δk = dot(q, u)
        u .-= δk .* w .+ γprev .* wprev
        y = copy(u); MadCore.solve_abs_linear_system!(ls, y)
        γk = sqrt(max(dot(u, y), zero(T)))
        (isfinite(δk) && isfinite(γk)) || break      # a breakdown: keep the last subproblem solution
        push!(dg, δk); push!(od, γk)
        h, onb = _tr_tridiag(dg, od, γ0, Δ)
        (γk * abs(h[end]) <= tol * γ0 || γk <= eps(T) * γ0) && break
        wprev = w; w = u ./ γk; q = y ./ γk; γprev = γk
    end
    isempty(h) && return (zero(b), :maxiter)
    ic === nothing || (ic.last_norm = norm(h); ic.kry = (Q = Q[1:length(h)], dg = copy(dg[1:length(h)]), od = copy(od[1:length(h)]), β = γ0))
    x = zero(b)
    for i in eachindex(h)
        x .+= h[i] .* Q[i]
    end
    E = _safe_tridiag_eigen(dg[1:length(h)], od[1:length(h)-1])
    λmin = E === nothing ? zero(T) : minimum(E[1])
    status = !onb ? :newton : (λmin < zero(T) ? :npc : :boundary)
    return (x, status)
end

# Truncated MinAres on K x = b (Mike Saunders's suggestion), preconditioned by M = L|D|Lᵀ through
# the same M-orthonormal Lanczos process as GLTR (x = Q y, ‖x‖_M = ‖y‖). The MinAres iterate of a
# k-dimensional space minimizes ‖K r‖, which in Lanczos terms is ‖T̄ₖ₊₁ (β e₁ - T̄ₖ y)‖ and needs the
# next Lanczos step. It stops when that residual is small (:newton), when Tₖ gains a negative
# eigenvalue (:npc: from the previous iterate along the leftmost Ritz vector, signed for descent, to
# the boundary), or when ‖x‖_M passes Δ (:boundary: on the segment between the last two iterates).
function _trunc_minares(K, uplo, ls, b::AbstractVector{T}, radius_factor, itmax, tol, ic = nothing; Δabs = NaN, linesearch = false, rel_curv_tol = zero(T), flat_floor = zero(T)) where {T}
    y0 = copy(b); MadCore.solve_abs_linear_system!(ls, y0)
    β = sqrt(max(dot(b, y0), zero(T)))
    β <= zero(T) && return (zero(b), :newton)
    Δ = linesearch ? T(Inf) : isnan(Δabs) ? radius_factor * β : T(Δabs)
    Q = Vector{Vector{T}}()
    wprev = zero(b); w = b ./ β; q = y0 ./ β
    dg = T[]; od = T[]; γprev = zero(T)
    u = similar(b)
    lanczos!() = begin
        push!(Q, copy(q))
        mul!(u, Symmetric(K, uplo), q)
        δk = dot(q, u)
        u .-= δk .* w .+ γprev .* wprev
        yv = copy(u); MadCore.solve_abs_linear_system!(ls, yv)
        γk = sqrt(max(dot(u, yv), zero(T)))
        push!(dg, δk); push!(od, γk)
        wprev = w; γprev = γk
        γk > eps(T) * β && (w = u ./ γk; q = yv ./ γk)
        return γk
    end
    # T̄ₖ: (k+1)×k
    Tbar(k) = (M = zeros(T, k + 1, k); for i in 1:k; M[i, i] = dg[i]; M[i+1, i] = od[i]; i > 1 && (M[i-1, i] = od[i-1]); end; M)
    xof(yk) = (x = zero(b); for (i, qi) in enumerate(Q[1:length(yk)]); x .+= yk[i] .* qi; end; x)
    γ = lanczos!()
    yprev = T[]
    status = :maxiter; ylast = T[]
    for k in 1:itmax
        γ = lanczos!()                       # k+1 Lanczos steps: T̄ₖ₊₁ available
        (all(isfinite, dg) && all(isfinite, od)) || break
        Tk = SymTridiagonal(dg[1:k], od[1:k-1])
        F = _safe_tridiag_eigen(dg[1:k], od[1:k-1])
        F === nothing && break
        F = (values = F[1], vectors = F[2])
        if F.values[1] < zero(T)
            # negative curvature in the space: from the previous iterate along the leftmost Ritz vector
            v = F.vectors[:, 1]
            if ic !== nothing || (linesearch && rel_curv_tol > zero(T))
                dv = xof(v); Kd = similar(dv); mul!(Kd, Symmetric(K, uplo), dv)
                cK = dot(dv, Kd); dK = [abs(K[i, i]) for i in axes(K, 1)]
                rK = cK / dot(dv, dK .* dv)
                ic === nothing || (ic.last_rq = Float64(cK / dot(dv, dv)))
                ic === nothing || push!(ic.npc_log, (Float64(F.values[1]), Float64(F.values[end]), Float64(abs(v[1])),
                    Float64(cK / dot(dv, dv)), Float64(rK)))
                # curvature at round-off level relative to the diagonal: the modified-pivot step
                if linesearch && rK > -rel_curv_tol
                    yf = y0
                    if flat_floor > zero(T)
                        yf = copy(b)
                        old = MadCore.set_abs_floor!(ls, flat_floor)
                        MadCore.solve_abs_linear_system!(ls, yf)
                        old === nothing || MadCore.set_abs_floor!(ls, old)
                    end
                    ic === nothing || (ic.cg_iters += length(dg); ic.last_norm = sqrt(max(dot(b, yf), zero(T))))
                    return (yf, :flat)
                end
            end
            yb = isempty(yprev) ? zeros(T, k) : vcat(yprev, zeros(T, k - length(yprev)))
            g = Tk * yb .- vcat(β, zeros(T, k - 1))           # model gradient in the space
            dot(g, v) > zero(T) && (v = -v)
            if linesearch
                # no trust region: the curvature direction alone, from the current point (descent for
                # q there: β v₁ ≥ 0), of length |λ₁| (its curvature); the line search sets the step
                v = β * v[1] < zero(T) ? -v : v
                # combined with the MinAres step before the detection (a descent direction for q)
                yb0 = (isempty(yprev) || β * yprev[1] <= zero(T)) ? zeros(T, k) : vcat(yprev, zeros(T, k - length(yprev)))
                yc = yb0 .+ abs(F.values[1]) .* v
                # keep the combination only if it is itself a negative-curvature direction for the
                # model (β y₁ ≥ 0 already gives descent), so Armijo holds for every small α
                ylast = dot(yc, Tk * yc) < zero(T) ? yc : abs(F.values[1]) .* v
                status = :npc; break
            end
            a = dot(v, v); bb = 2dot(yb, v); cc = dot(yb, yb) - Δ^2
            τ = (-bb + sqrt(max(bb^2 - 4a * cc, zero(T)))) / (2a)
            ylast = yb .+ τ .* v; status = :npc; break
        end
        A = Tbar(k + 1) * (hcat(Tbar(k)) )                       # (k+2)×k, K² restricted
        rhs = Tbar(k + 1) * vcat(β, zeros(T, k))                 # T̄ₖ₊₁ β e₁
        yk = try
            A \ rhs                                            # min ‖T̄ₖ₊₁ (β e₁ - T̄ₖ y)‖
        catch
            break
        end
        all(isfinite, yk) || break
        if !isempty(yprev) && norm(yk) < norm(yprev) - 1e-12 * norm(yprev)
            ic === nothing || (ic.nonmonotone += 1)
        end
        if norm(yk) >= Δ
            yb = isempty(yprev) ? zeros(T, k) : vcat(yprev, zeros(T, k - length(yprev)))
            d = yk .- yb
            a = dot(d, d); bb = 2dot(yb, d); cc = dot(yb, yb) - Δ^2
            τ = (-bb + sqrt(max(bb^2 - 4a * cc, zero(T)))) / (2a)
            ylast = yb .+ τ .* d; status = :boundary; break
        end
        res = norm(vcat(β, zeros(T, k)) .- Tbar(k) * yk)
        ylast = yk; yprev = yk
        if linesearch && dot(yk, β .* (1:k .== 1)) < zero(T)   # not a descent direction for q: flip it
            ylast = -yk
        end
        (res <= tol * β || γ <= eps(T) * β) && (status = :newton; break)
    end
    ic === nothing || (ic.cg_iters += length(dg); ic.last_norm = norm(ylast))
    return (isempty(ylast) ? zero(b) : xof(ylast), status)
end

# Trust-region backtracking for GLTR (npc_max_resolves): the subproblem of this iteration re-solved
# in its Krylov space with Δ = ‖x‖_M / 2, and the step recovered from the new primal step. false when
# there is nothing to re-solve (no GLTR step this iteration, or the budget is spent).
_npc_resolve!(ic, solver) = false
function _npc_resolve!(ic::InertiaNegativeCurvature, solver::AbstractMadNLPSolver{T}) where {T}
    opt = get_opt(solver)
    (ic.kry === nothing || ic.kry === :ls || ic.resolves >= opt.npc_max_resolves || isnan(ic.last_norm)) && return false
    kkt = get_kkt(solver)
    kkt isa SparseCondensedKKTSystem || return false
    K = ic.kry
    Δ = ic.last_norm / 2
    h, _ = _tr_tridiag(K.dg, K.od, K.β, Δ)
    ic.resolves += 1; ic.total_resolves += 1
    ic.last_norm = norm(h)
    d, p = get_d(solver), get_p(solver)
    copyto!(full(d), full(p))
    MadCore.solve_kkt_with!(kkt, d, function (wx)
        fill!(wx, zero(T))
        for i in eachindex(h)
            wx .+= h[i] .* K.Q[i]
        end
        wx
    end)
    _truncated_duals!(opt.npc_dual_rule, solver, kkt, d, p)
    return true
end

# Forward tracking (npc_forward_max) for a :minares_ls curvature step accepted in full: the primal
# part of the step doubled while the trial point stays acceptable to the filter and its barrier
# objective decreases. Leaves the last accepted trial point in x_trial.
_npc_forward!(ic, solver, args...) = nothing
function _npc_forward!(ic::InertiaNegativeCurvature, solver::AbstractMadNLPSolver{T}, theta, varphi, varphi_d, switching_condition) where {T}
    opt = get_opt(solver)
    (opt.npc_forward_max > 0 && opt.npc_subproblem === :minares_ls && ic.last_stop === :npc && ic.kry === :ls) || return
    d = get_d(solver)
    xt = copy(full(get_x_trial(solver))); ct = copy(get_c_trial(solver)); ot = get_obj_val_trial(solver)
    varphi_best = get_varphi(ot, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), get_mu(solver))
    for _ in 1:opt.npc_forward_max
        primal(d) .*= 2
        amax = get_alpha_max(primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)), primal(d), get_tau(solver))
        ok = amax >= one(T)
        if ok
            copyto!(full(get_x_trial(solver)), full(get_x(solver)))
            axpy!(one(T), primal(d), primal(get_x_trial(solver)))
            set_obj_val_trial!(solver, eval_f_wrapper(solver, get_x_trial(solver)))
            eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver))
            th = get_theta(get_c_trial(solver))
            vp = get_varphi(get_obj_val_trial(solver), get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), get_mu(solver))
            armijo = is_armijo(vp, varphi, opt.eta_phi, one(T), varphi_d)
            ft = get_ftype(get_filter(solver), theta, th, varphi, vp, switching_condition, armijo,
                get_theta_min(solver), opt.obj_max_inc, opt.gamma_theta, opt.gamma_phi, has_constraints(solver))
            ok = isfinite(vp) && ft in ("f", "h") && vp < varphi_best
            if ok
                xt .= full(get_x_trial(solver)); ct .= get_c_trial(solver); ot = get_obj_val_trial(solver); varphi_best = vp
                set_ftype!(solver, ft)
                continue
            end
        end
        primal(d) ./= 2
        copyto!(full(get_x_trial(solver)), xt); copyto!(get_c_trial(solver), ct); set_obj_val_trial!(solver, ot)
        break
    end
    return
end

# The duals of a truncated Steihaug step (see the option npc_dual_rule); d holds the step with the
# recovered duals, p the right-hand side.
function _truncated_duals!(rule, solver::AbstractMadNLPSolver{T}, kkt, d, p) where {T}
    rule === :recover && return
    n = size(kkt.aug_com, 1)
    ns = length(kkt.ind_ineq)
    if rule === :fixed
        dx = view(full(d), 1:n)
        mul!(kkt.buffer2, kkt.jt_csc', dx)
        view(full(d), (n + 1):(n + ns)) .= view(kkt.buffer2, kkt.ind_ineq)
        fill!(dual(d), zero(T)); fill!(dual_lb(d), zero(T)); fill!(dual_ub(d), zero(T))
    elseif rule === :lsq
        # the residual of the first block row with the recovered multipliers, then the correction
        # δy minimizing ‖r_x - Jᵀ δy‖ (CG on J Jᵀ + εI)
        w = get__w3(solver)
        copyto!(full(w), full(p))
        mul!(w, kkt, d, -one(T), one(T))
        rx = full(w)[1:n]
        Jt = kkt.jt_csc
        m = size(Jt, 2)
        rhs = Jt' * rx
        y = zeros(T, m); r = copy(rhs); dirn = copy(r); rr = dot(r, r); nr = sqrt(rr)
        for _ in 1:200
            sqrt(rr) <= 1e-10 * max(nr, eps(T)) && break
            q = Jt' * (Jt * dirn) .+ T(1e-12) .* dirn
            α = rr / dot(dirn, q)
            y .+= α .* dirn
            r .-= α .* q
            rr_new = dot(r, r)
            dirn .= r .+ (rr_new / rr) .* dirn
            rr = rr_new
        end
        dual(d) .+= y
    else
        error("npc_dual_rule: unknown rule $rule (use :recover, :fixed or :lsq)")
    end
    return
end

function _steihaug_step!(ic, solver::AbstractMadNLPSolver{T}, kkt, ls, num_neg) where {T}
    opt = get_opt(solver)
    ic.kry = nothing; ic.resolves = 0
    (get_mu(solver) < opt.npc_mu_min || (ic.in_restoration && !opt.npc_in_restoration)) && return inertia_correction!(ic.base, solver; factorized = true)
    # the radius follows how the previous boundary/curvature step fared in the line search
    isnan(ic.radius) && (ic.radius = Float64(opt.npc_radius_factor))
    if opt.npc_radius_rule === :tr
        if ic.last_stop in (:boundary, :npc) && !isnan(ic.last_norm)
            α = Float64(get_alpha(solver))
            ic.delta = α >= 0.9 ? 2 * ic.last_norm : max(α, 1.0e-8) * ic.last_norm
        end
    elseif opt.npc_adaptive_radius && ic.last_stop in (:boundary, :npc)
        α = Float64(get_alpha(solver))
        ic.radius = α >= 0.9 ? min(2 * ic.radius, 1.0e3) : α < 0.25 ? max(ic.radius / 2, 1.0e-3) : ic.radius
    end
    # many negative pivots, or boundary/curvature stops in a row: the regularized step instead
    n = size(kkt.aug_com, 1)
    if opt.npc_subproblem !== :minares_ls && (num_neg > max(opt.npc_max_neg, opt.npc_max_neg_fraction * n) || ic.streak >= opt.npc_fallback_streak)
        ic.streak = 0; ic.last_stop = :none; ic.regularized_steps += 1
        return inertia_correction!(ic.base, solver; factorized = true)
    end
    d, p = get_d(solver), get_p(solver)
    K = kkt.aug_com
    uplo = istril(K) ? :L : :U
    st = Ref(:maxiter)
    copyto!(full(d), full(p))
    MadCore.solve_kkt_with!(kkt, d, function (wx)
        Δabs = opt.npc_radius_rule === :tr ? ic.delta : NaN
        opt.npc_subproblem === :minares_ls && (ic.kry = :ls)
        x, s = opt.npc_subproblem === :gltr ? _gltr(K, uplo, ls, copy(wx), ic.radius, opt.npc_cg_max_iter, NPC_CG_TOL, ic; Δabs) :
            opt.npc_subproblem === :minares ? _trunc_minares(K, uplo, ls, copy(wx), ic.radius, opt.npc_cg_max_iter, NPC_CG_TOL, ic; Δabs) :
            opt.npc_subproblem === :minares_ls ? _trunc_minares(K, uplo, ls, copy(wx), ic.radius, opt.npc_cg_max_iter, NPC_CG_TOL, ic; linesearch = true, rel_curv_tol = opt.npc_rel_curvature_tol, flat_floor = opt.npc_flat_floor) :
            _steihaug(K, uplo, ls, copy(wx), ic.radius, opt.npc_cg_max_iter, NPC_CG_TOL, ic; Δabs)
        st[] = s
        copyto!(wx, x)
    end)
    s = st[]
    s === :newton || _truncated_duals!(opt.npc_dual_rule, solver, kkt, d, p)
    s === :newton ? (ic.newton_steps += 1) : s === :npc ? (ic.npc_steps += 1) : (ic.fallback_steps += 1)
    s === :boundary && (ic.boundary_steps += 1)
    s === :maxiter && (ic.maxiter_steps += 1)
    ic.last_stop = s
    ic.streak = s in (:boundary, :npc) ? ic.streak + 1 : 0
    return true
end

# InertiaLDLNegativeCurvature: one LDLᵀ of the unregularized condensed matrix
function _npc_ldl!(ic, solver::AbstractMadNLPSolver{T}, kkt) where {T}
    opt = get_opt(solver)
    # no carried shift where _steihaug_step! hands the iteration to the δ_w schedule (restoration,
    # μ below npc_mu_min): that schedule starts from the unshifted matrix
    carry = opt.npc_carry_shift && ic.steihaug && !(ic.in_restoration && !opt.npc_in_restoration) &&
        get_mu(solver) >= opt.npc_mu_min
    if carry && opt.npc_carry_alpha && isfinite(ic.dused) && get_cnt(solver).k > 0
        # trials of the last line search: backtracking, not the fraction to the boundary
        l = get_cnt(solver).l
        l > 1 && (ic.dcarry = max(ic.dcarry, ic.dused))
        # after many trials: double a positive δ; from δ = 0, start at a δ that scales with the
        # optimality error (Levenberg–Marquardt), so that it fades near a solution
        if opt.npc_carry_bt_double > 0 && l > opt.npc_carry_bt_double
            ic.dcarry = max(ic.dcarry, ic.dused > 0 ? 2ic.dused :
                min(opt.first_hessian_perturbation, get_inf_barrier(solver)))
        end
    end
    δ = carry ? T(ic.dcarry) : zero(T)
    # npc_carry_zero_first: factorize at δ = 0 first, then at the carried δ if the inertia is wrong
    zf = carry && opt.npc_carry_zero_first && δ > zero(T)
    zf && (δ = zero(T))
    carry && (ic.dused = NaN)
    set_del_w!(solver, δ); set_del_c!(solver, zero(T))
    δ > zero(T) && regularize_diagonal!(kkt, δ, zero(T))
    ls = kkt.linear_solver
    retries = carry ? opt.npc_carry_retry + zf : 0
    # npc_carry_eq: the equality shift of the condensed matrix carried like δ (raised on a wrong
    # inertia before δ is, as the equality-shift retry of the δ_w schedule)
    eqs = kkt.eq_shift
    careq = carry && opt.npc_carry_eq && !isempty(kkt.ind_eq) && eqs.retry
    careq && ic.eqc > eqs.base && (eqs.override = T(ic.eqc))
    num_pos, num_zero, num_neg = 0, 0, 0
    @label refactor
    factorize_wrapper!(solver)
    # the fallback to the δ_w schedule starts from the unshifted matrix
    fallback() = δ > zero(T) ? (regularize_diagonal!(kkt, -δ, zero(T)); set_del_w!(solver, zero(T));
        inertia_correction!(ic.base, solver)) : inertia_correction!(ic.base, solver; factorized = true)
    MadCore.is_factorized(ls) || (carry && push!(ic.dtrace, (Float64(δ), -1.0, 9.0, Float64(get_inf_barrier(solver)))); return fallback())
    num_pos, num_zero, num_neg = inertia(ls)
    carry && push!(ic.dtrace, (Float64(δ), Float64(num_neg), num_zero == 0 ? 0.0 : 8.0, Float64(get_inf_barrier(solver))))
    if is_inertia_correct(kkt, num_pos, num_zero, num_neg)
        ic.last_stop = :none; ic.streak = 0
        if carry
            ic.dused = Float64(δ)
            δ > zero(T) && (ic.dlast = Float64(δ))
            ic.csucc += 1
            careq && ic.eqc > 0 && ic.csucc >= opt.npc_carry_hold &&
                (ic.eqc = ic.eqc / eqs.factor <= eqs.base ? 0.0 : Float64(ic.eqc / eqs.factor))
            local_phase = opt.npc_carry_reset_tol > zero(T) && get_inf_barrier(solver) < opt.npc_carry_reset_tol
            δn = (opt.npc_carry_rule === :reset || local_phase) ? zero(T) :
                ic.csucc >= opt.npc_carry_hold ? (ic.csucc = 0; δ * opt.perturb_dec_fact) : δ
            ic.dcarry = δn < opt.min_hessian_perturbation ? 0.0 : Float64(δn)
        end
        solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver)) && return true
        carry && push!(ic.dtrace, (Float64(δ), 0.0, 7.0, NaN))   # refinement failed: fallback
        return fallback()
    end
    num_zero == 0 || return fallback()   # a failed or singular factorization
    if zf
        zf = false; retries -= 1
        δn = T(ic.dcarry)
        regularize_diagonal!(kkt, δn - δ, zero(T)); δ = δn; set_del_w!(solver, δ)
        @goto refactor
    end
    if careq && eqs.current < eqs.max
        # raise the equality shift first; δ keeps its value
        ic.csucc = 0
        ic.eqc = Float64(min(eqs.current * eqs.factor, eqs.max))
        if retries > 0
            retries -= 1
            eqs.override = T(ic.eqc)
            @goto refactor
        end
    elseif carry
        ic.csucc = 0
        inc = opt.npc_carry_inc > zero(T) ? opt.npc_carry_inc :
            opt.npc_carry_inc < zero(T) && ic.dlast == 0 ? opt.perturb_inc_fact_first : opt.perturb_inc_fact
        ic.dcarry = opt.npc_carry_back && δ > zero(T) && ic.dlast > δ ? ic.dlast :   # back to the last δ that worked
            δ > zero(T) ? Float64(min(δ * inc, opt.max_hessian_perturbation)) :
            ic.dlast > 0 ? Float64(max(opt.min_hessian_perturbation, opt.perturb_dec_fact * ic.dlast)) :
            Float64(opt.first_hessian_perturbation)
        # npc_carry_retry: refactorize at the raised δ before taking a curvature step
        if retries > 0
            retries -= 1
            δn = T(ic.dcarry)
            regularize_diagonal!(kkt, δn - δ, zero(T))
            δ = δn
            set_del_w!(solver, δ)
            @goto refactor
        end
    end
    if ic.steihaug
        ic.last_rq = NaN
        r = _steihaug_step!(ic, solver, kkt, ls, num_neg)
        if carry && opt.npc_carry_rq && isfinite(ic.last_rq) && ic.last_rq < 0
            ic.dcarry = Float64(min(max(ic.dcarry, δ + 2abs(ic.last_rq)), opt.max_hessian_perturbation))
        end
        return r
    end
    d, p = get_d(solver), get_p(solver)
    n = size(kkt.aug_com, 1)
    K = kkt.aug_com
    uplo = istril(K) ? :L : :U
    # the modified Newton step of L|D|Lᵀ, and the condensed right-hand side
    bref = Ref{Any}(nothing)
    copyto!(full(d), full(p))
    MadCore.solve_kkt_with!(kkt, d, wx -> (bref[] = copy(wx); MadCore.solve_abs_linear_system!(ls, wx)))
    b = bref[]
    ic.fallback_steps += 1     # counted as a modified step; a curvature term below makes it an npc step
    (get_mu(solver) < opt.npc_mu_min || (ic.in_restoration && !opt.npc_in_restoration)) && return true
    # the most negative pivot not in a 2×2 block, and its direction p = W Pᵀ L⁻ᵀ eᵢ (pᵀ K p = dᵢ)
    info = MadCore.abs_pivot_info(ls)
    i, di = 0, zero(T)
    for j in eachindex(info.d)
        info.pair[j] == 0 && info.d[j] < di && ((i, di) = (j, info.d[j]))
    end
    i == 0 && return true
    v = zeros(T, n); v[i] = one(T)
    MadCore.solve_half_lower!(ls, v, false)
    _project_eq!(v, kkt)
    Kv = similar(v); mul!(Kv, Symmetric(K, uplo), v)
    vKv = dot(v, Kv)
    vKv < zero(T) || return true          # no negative curvature left in the null space
    dxm = view(full(d), 1:n)
    g = similar(v); mul!(g, Symmetric(K, uplo), dxm); g .-= b      # model gradient at the modified step
    gv = dot(g, v)
    gv > zero(T) && (v .*= -one(T); gv = -gv)
    # the length that minimizes the model with the curvature taken in absolute value
    len = abs(gv) / abs(vKv) * norm(v)
    len < opt.npc_min_length_fraction * norm(dxm) && (len = norm(dxm))
    v .*= len / norm(v)
    dxm .+= v
    mul!(kkt.buffer2, kkt.jt_csc', v)
    ns = length(kkt.ind_ineq)
    view(full(d), (n + 1):(n + ns)) .+= view(kkt.buffer2, kkt.ind_ineq)
    ic.fallback_steps -= 1; ic.npc_steps += 1
    return true
end

function inertia_correction!(
    inertia_corrector::InertiaFree,
    solver::AbstractMadNLPSolver{T}
    ) where T
    n_trial = 0
    del_w_prev = zero(T)
    del_c_prev = zero(T)
    set_del_w!(solver, zero(T))
    set_del_c!(solver, zero(T))

    @trace(get_logger(solver),"Inertia-free regularization started.")
    dx = primal(get_d(solver))
    p0 = inertia_corrector.p0
    d0 = inertia_corrector.d0
    t = inertia_corrector.t
    n = primal(d0)
    wx= inertia_corrector.wx
    g = inertia_corrector.g

    set_g_ifr!(solver,g)
    set_aug_rhs_ifr!(solver, get_kkt(solver), p0)

    factorize_wrapper!(solver)

    solve_status = solve_refine_wrapper!(
        d0, solver, p0, get__w3(solver),
    ) && solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver),
    )
    copyto!(t,dx)
    axpy!(-one(eltype(t)), n, t)

    while !curv_test(t,n,g,get_kkt(solver),wx,get_opt(solver).inertia_free_tol) || !solve_status
        @debug(get_logger(solver),"Primal-dual perturbed.")
        if n_trial == 0
            set_del_w!(solver, get_del_w_last(solver)==.0 ? get_opt(solver).first_hessian_perturbation :
                max(get_opt(solver).min_hessian_perturbation,get_opt(solver).perturb_dec_fact*get_del_w_last(solver))
                    )
        else
            set_del_w!(solver, get_del_w(solver) * (get_del_w_last(solver)==.0 ? get_opt(solver).perturb_inc_fact_first : get_opt(solver).perturb_inc_fact))
            if get_del_w(solver)>get_opt(solver).max_hessian_perturbation
                get_cnt(solver).k+=1
                @debug(get_logger(solver),"Primal regularization is too big. Switching to restoration phase.")
                return false
            end
        end
        set_del_c!(solver, get_opt(solver).jacobian_regularization_value * get_mu(solver)^(get_opt(solver).jacobian_regularization_exponent))
        regularize_diagonal!(get_kkt(solver), get_del_w(solver) - del_w_prev, get_del_c(solver) - del_c_prev)
        del_w_prev = get_del_w(solver)
        del_c_prev = get_del_c(solver)

        factorize_wrapper!(solver)
        solve_status = solve_refine_wrapper!(
            d0, solver, p0, get__w3(solver)
        ) && solve_refine_wrapper!(
            get_d(solver), solver, get_p(solver), get__w4(solver)
        )
        copyto!(t,dx)
        axpy!(-one(eltype(t)), n, t)

        n_trial += 1
    end

    get_del_w(solver) != 0 && (set_del_w_last!(solver, get_del_w(solver)))
    return true
end

function inertia_correction!(
    inertia_corrector::InertiaIgnore,
    solver::AbstractMadNLPSolver{T}
    ) where T

    n_trial = 0
    del_w_prev = zero(T)
    del_c_prev = zero(T)
    set_del_w!(solver, zero(T))
    set_del_c!(solver, zero(T))

    @trace(get_logger(solver),"Inertia-based regularization started.")

    factorize_wrapper!(solver)

    solve_status = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver),
    )
    while !solve_status
        @debug(get_logger(solver),"Primal-dual perturbed.")
        if n_trial == 0
            set_del_w!(solver, get_del_w_last(solver)==zero(T) ? get_opt(solver).first_hessian_perturbation :
                max(get_opt(solver).min_hessian_perturbation,get_opt(solver).perturb_dec_fact*get_del_w_last(solver)))
        else
            set_del_w!(solver, get_del_w(solver) * (get_del_w_last(solver)==zero(T) ? get_opt(solver).perturb_inc_fact_first : get_opt(solver).perturb_inc_fact))
            if get_del_w(solver)>get_opt(solver).max_hessian_perturbation
                get_cnt(solver).k+=1
                @debug(get_logger(solver),"Primal regularization is too big. Switching to restoration phase.")
                return false
            end
        end
        set_del_c!(solver, get_opt(solver).jacobian_regularization_value * get_mu(solver)^(get_opt(solver).jacobian_regularization_exponent))
        regularize_diagonal!(get_kkt(solver), get_del_w(solver) - del_w_prev, get_del_c(solver) - del_c_prev)
        del_w_prev = get_del_w(solver)
        del_c_prev = get_del_c(solver)

        factorize_wrapper!(solver)
        solve_status = solve_refine_wrapper!(
            get_d(solver), solver, get_p(solver), get__w4(solver)
        )
        n_trial += 1
    end
    get_del_w(solver) != 0 && (set_del_w_last!(solver, get_del_w(solver)))
    return true
end

function curv_test(t,n,g,kkt,wx,inertia_free_tol)
    mul_hess_blk!(wx, kkt, t)
    dot(wx,t) + max(dot(wx,n)-dot(g,n),0) - inertia_free_tol*dot(t,t) >=0
end
