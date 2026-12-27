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

# The callback's initialization from the model's current data: the objective sense, the starting point
# (with the slacks and, under MakeParameter, the fixed values) and its bounds, the starting constraint
# multipliers and the right-hand side.
function _initialize_callback!(solver::AbstractMadNLPSolver)
    opt = get_opt(solver)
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
    return
end

function initialize!(solver::AbstractMadNLPSolver{T}) where {T}

    nlp = get_nlp(solver)
    opt = get_opt(solver)

    # Initializing variables
    @trace(get_logger(solver), "Initializing variables.")
    _initialize_callback!(solver)
    fill!(get_jacl(solver), zero(T))
    # the multipliers of the variables without bounds are zero, also of those held since an earlier solve
    fill!(full(get_zl(solver)), zero(T))
    fill!(full(get_zu(solver)), zero(T))
    fill!(get_zl_r(solver), T(opt.bound_mult_init_val))
    fill!(get_zu_r(solver), T(opt.bound_mult_init_val))

    # Initializing scaling factors: computed at the starting point, unless kept by `reset!`
    cb = get_cb(solver)
    if !opt.nlp_scaling
        unit_scaling!(cb)
    elseif !cb.scaled[]
        compute_scaling!(cb, get_x(solver), opt.nlp_scaling_max_gradient)
    end
    apply_scaling!(cb, get_x(solver), get_xl(solver), get_xu(solver), get_y(solver), get_rhs(solver), get_ind_ineq(solver))

    # Initializing KKT system
    initialize!(get_kkt(solver))

    # Initializing jacobian and gradient
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    eval_grad_f_wrapper!(solver, get_f(solver),get_x(solver))


    @trace(get_logger(solver),"Initializing constraint duals.")
    if !get_opt(solver).dual_initialized
        initialize_dual(solver, opt.dual_initialization_method)
    end
    _zero_free_multipliers!(get_y(solver), get_cb(solver))

    # Initializing
    set_obj_val!(solver, eval_f_wrapper(solver, get_x(solver)))
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver))
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))

    theta = get_theta(get_c(solver))
    set_theta_max!(solver, T(1e4)*max(one(T),theta))
    set_theta_min!(solver, T(1e-4)*max(one(T),theta))
    set_mu!(solver, get_barrier(solver).mu_init)
    set_tau!(solver, max(get_opt(solver).tau_min, one(T) - get_barrier(solver).mu_init))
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
    # The callback's x0: under MakeParameter it excludes the fixed variables, as get_x does.
    cb = get_cb(solver)
    x0 = variable(get_x(solver))
    x0 .= get_x0(cb)
    # A callback that keeps the fixed variables (the dense one under MakeParameter) sets them to their
    # values, as initialize! does; the bounds it would relax are copies, as the solver's are already set.
    treat_fixed_variable_initialize!(cb, x0, copy(NLPModels.get_lvar(cb)), copy(NLPModels.get_uvar(cb)))

    set_obj_val!(solver, eval_f_wrapper(solver, get_x(solver)))
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver))
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))

    theta = get_theta(get_c(solver))
    set_theta_max!(solver, T(1e4)*max(one(T),theta))
    set_theta_min!(solver, T(1e-4)*max(one(T),theta))
    set_mu!(solver, get_barrier(solver).mu_init)
    set_tau!(solver, max(get_opt(solver).tau_min, one(T) - get_barrier(solver).mu_init))
    empty!(get_filter(solver))
    get_RR(solver) === nothing || reset!(get_RR(solver))
    get_cnt(solver).tiny_step = false
    push!(get_filter(solver), (get_theta_max(solver),-T(Inf)))

    return REGULAR
end

"""
    reset!(solver::MadNLPSolver; check_structure = true, reanalyze = false, rescale = true) -> solver

Return `solver` to the state of a new solver for the same model, reusing its memory: the KKT
system, the linear solvers with their symbolic analysis (unless `reanalyze = true`), and the
buffers. The next [`solve!`](@ref) initializes from the model's current data, counts its
iterations from zero and its wall-time limit from `reset!`.

Change the model in place before calling `reset!`: its function values (e.g. parameters), objective
sense, starting point, initial multipliers and bound values, but not its structure (dimensions,
sparsity patterns, which variables are fixed, which constraints are equalities); which bounds are
finite may change. Bounds must be consistent, as when the solver is built: no lower bound above its
upper bound once both are relaxed by `bound_relax_factor`, and none NaN. Under `fixed_variable_treatment = RelaxBound` or `HoldFixed`, which
variables are fixed may change, and under `equality_treatment = RelaxEquality` or `HoldEquality`,
which constraints are equalities: `RelaxBound` and `RelaxEquality` build nothing on them, and
`HoldFixed` and `HoldEquality` keep room for every bound and refill their index sets in place.
A wrapper model's data is copied from its inner model.

Options keep their current values, including those passed to an earlier `solve!(solver; kwargs...)`,
but options read only at construction keep the effect they had then: those that select or configure
the solver's components (the preset, callback, KKT system and its options, linear solver,
quasi-Newton approximation, fixed-variable and equality treatments, scaler, shifts, ordering,
iterator, inertia correction and intermediate callback), `blas_num_threads`, the print levels, and
the values computed from `tol` (the default `mu_min` and the iterative-refinement tolerances).

As the constructor does, `reset!` reopens (truncates) `output_file`, disables the garbage collector
if `disable_garbage_collector` is set, and empties `get_output(solver)`.

Keyword arguments:
- `check_structure`: check that the structure is unchanged, and throw an `ArgumentError` if it
  changed.
- `reanalyze`: make the next factorization redo the linear solvers' symbolic analysis; a linear
  solver whose analysis reads only the sparsity pattern may ignore it (see `reset!(linear_solver)`).
- `rescale`: compute the scaling of the objective and the constraints again, at the next starting
  point, as a new solver does (with `nlp_scaling`). With `rescale = false`, the next solve keeps the
  scales of the last, and skips the evaluations of the gradient and the Jacobian that compute them:
  the same scaling across a sequence of solves, from a solver that has computed one.
"""
function reset!(
        solver::MadNLPSolver{T}; check_structure::Bool = true, reanalyze::Bool = false, rescale::Bool = true,
    ) where {T}
    start_time = _now()
    cb, opt, logger = get_cb(solver), get_opt(solver), get_logger(solver)
    # the steps that can fail come first, so that their failure leaves the solver as it was
    if check_structure
        nlp = _user_model(cb.nlp)
        _check_bounds(nlp, opt.bound_relax_factor)
        _check_structure(cb)
    end
    file = opt.output_file == "" ? nothing : open(opt.output_file, "w+")
    _copy_meta!(cb.nlp)
    _update_bounds!(cb)
    reset!(get_kkt(solver); reanalyze)
    rescale && (cb.scaled[] = false)  # else the next solve keeps the scales of the last
    reset!(get_iterator(solver))
    reset!(get_cnt(solver); start_time)
    # the iteration's state, as in a new solver (`foreach` over a tuple is unrolled, so each call
    # is static)
    foreach(
        set! -> set!(solver, zero(T)), (
            set_obj_val!, set_obj_val_trial!, set_inf_pr!, set_inf_du!, set_inf_compl!, set_inf_compl_mu!,
            set_theta_min!, set_theta_max!, set_mu!, set_tau!, set_alpha!, set_alpha_z!, set_del_w!,
            set_del_w_last!, set_del_c!,
        )
    )
    fill!(full(get_f(solver)), zero(T))
    # the KKT vectors, zero as in a new solver: the bound blocks have room past their active
    # entries, which must stay zero when the bounds change
    foreach(
        v -> fill!(full(v), zero(T)),
        (get_d(solver), get_p(solver), get__w1(solver), get__w2(solver), get__w3(solver), get__w4(solver)),
    )
    set_ftype!(solver, " ")
    empty!(get_filter(solver))
    empty!(get_output(solver))
    reset!(get_inertia_corrector(solver))
    get_RR(solver) === nothing || reset!(get_RR(solver))
    (wd = watchdog_state(solver)) === nothing || reset!(wd)
    set_status!(solver, INITIAL)
    set_barrier_state!(solver, AdaptiveBarrierState())
    # as the constructor does: the log file opened again, and the garbage collector disabled
    finalize(logger)
    logger.file = file
    opt.disable_garbage_collector && (GC.enable(false); @warn(logger, "Julia garbage collector is temporarily disabled"))
    get_cnt(solver).init_time = _now() - start_time
    return solver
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
A new `barrier` option is applied only if it has the same type as the solver's current
barrier update; otherwise it is ignored with a warning.

"""
solve!(solver::AbstractMadNLPSolver; kwargs...) = solve!(solver, MadNLPExecutionStats(solver); kwargs...)
function solve!(
    solver::AbstractMadNLPSolver,
    stats::MadNLPExecutionStats;
    kwargs...
)
    if !isempty(kwargs)
        @warn(get_logger(solver),"The options set during resolve may not have an effect")
        ignored = set_options!(get_opt(solver), kwargs)
        isempty(ignored) || print_ignored_options(get_logger(solver), ignored)
        # The solver stores the barrier update with its concrete type, so only one of the same type
        # can replace it.
        barrier = get_opt(solver).barrier
        if barrier isa typeof(get_barrier(solver))
            set_barrier!(solver, barrier)
        else
            # keep the options consistent with the barrier update the solver uses
            get_opt(solver).barrier = get_barrier(solver)
            @warn(get_logger(solver), "The barrier update cannot change type during resolve; it is not changed")
        end
    end

    # If the solver has no variable (each of the model's variables fixed and removed, and no inequality
    # constraint, whose slack would be one), only initialize the callback from the model's current data
    # (for a wrapper model, its copy of its inner model's), at every call: there is no iteration state
    # to keep
    if get_n(solver) == 0
        _initialize_callback!(solver)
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

"""
    check_convergence!(solver, inf_total, compl)

Termination test of the regular phase, as in Ipopt. The solve succeeds when the scaled KKT error
`inf_total` is below `tol` and the dual infeasibility, constraint violation and complementarity of
the unscaled problem are below `dual_inf_tol`, `constr_viol_tol` and `compl_inf_tol`. An iterate
is acceptable under the `acceptable_*` counterparts of the same four tolerances. `compl` is the
complementarity at `mu = 0` that the convergence check has already computed (before the division
by `sc`). Returns the termination status, or `nothing` to continue.
"""
function check_convergence!(solver::AbstractMadNLPSolver, inf_total, compl)
    opt = get_opt(solver)
    cnt = get_cnt(solver)
    # The unscaled measures cost one more reduction, so only an iterate that already meets a
    # scaled tolerance computes them.
    if inf_total > max(opt.tol, opt.acceptable_tol)
        cnt.acceptable_cnt = 0
        return nothing
    end
    cb = get_cb(solver)
    obj_scale = cb.obj_scale[]
    (; inf_du, constr_viol) = get_unscaled_values(
        full(get_f(solver)), full(get_zl(solver)), full(get_zu(solver)), get_jacl(solver), get_c(solver),
        full(get_x(solver)), full(get_xl(solver)), full(get_xu(solver)),
        cb.ind_eq, get_ind_ineq(solver), cb.con_scale, length(variable(get_x(solver))),
        MadCore._keep_slacks(cb),
    )
    inf_du /= obj_scale
    inf_compl = compl / obj_scale
    if inf_total <= opt.tol && inf_du <= opt.dual_inf_tol &&
            constr_viol <= opt.constr_viol_tol && inf_compl <= opt.compl_inf_tol
        return SOLVE_SUCCEEDED
    end
    if inf_total <= opt.acceptable_tol && inf_du <= opt.acceptable_dual_inf_tol &&
            constr_viol <= opt.acceptable_constr_viol_tol && inf_compl <= opt.acceptable_compl_inf_tol
        cnt.acceptable_cnt < opt.acceptable_iter || return SOLVED_TO_ACCEPTABLE_LEVEL
        cnt.acceptable_cnt += 1
    else
        cnt.acceptable_cnt = 0
    end
    return nothing
end

# The phases of an iteration of regular!, each timed in its own field of the counters.

# residuals, printing and termination tests; a status to stop with (or nothing) and sc
function _check_convergence!(solver::AbstractMadNLPSolver{T}) where {T}
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver))
    # one reduction on a GPU, so the host waits for the device once here
    (; sd, sc, inf_pr, inf_du, inf_compl) = get_convergence_values(
        get_y(solver), get_c(solver),
        get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver),
        full(get_f(solver)), full(get_zl(solver)), full(get_zu(solver)), get_jacl(solver), T(get_opt(solver).s_max),
    )
    set_inf_pr!(solver, inf_pr)
    set_inf_du!(solver, inf_du)
    set_inf_compl!(solver, inf_compl)

    print_iter(solver)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating termination criteria.")
    !(get_intermediate_callback(solver)(solver, UserCallbackRegular())::Bool) && return (USER_REQUESTED_STOP, sc)
    status = check_convergence!(solver, get_inf_total(solver), inf_compl * sc)
    status === nothing || return (status, sc)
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
    update_barrier!(get_barrier(solver), solver, sc)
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
        reset!(wd)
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
        _update_monotone_RR!(get_barrier(solver), solver, sc)

        # compute the Newton step
        if !get_opt(solver).hessian_constant
            eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver); is_resto=true)
        end

        # solve the restoration phase primal-dual system with inertia correction
        @trace(get_logger(solver),"Solving restoration phase primal-dual system.")
        set_aug_RR!(get_kkt(solver), solver, RR)
        set_aug_rhs_RR!(solver, get_kkt(solver), RR, get_opt(solver).rho)
        inertia_correction!(get_inertia_corrector(solver), solver) || return RESTORATION_FAILED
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
# degen_iters_max). The determination then holds until `reset!`; Ipopt keeps it for the rest of a
# solve.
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

function inertia_correction!(
    inertia_corrector::InertiaBased,
    solver::AbstractMadNLPSolver{T}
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

    factorize_wrapper!(solver)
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
