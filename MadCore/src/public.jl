# The public API of MadCore: the names a user passes as options or calls, and what a solver
# or a linear solver built on MadCore needs. The packages of this repository are pinned to the
# same version and may use internal names.

const PUBLIC_NAMES = (
    # KKT systems
    :AbstractCondensedKKTSystem, :AbstractKKTSystem, :AbstractReducedKKTSystem,
    :AbstractUnreducedKKTSystem, :block_structure, :build_condensed_aug_coord!,
    :build_condensed_aug_symbolic, :build_hessian_structure, :build_kkt!,
    :compress_hessian!, :compress_jacobian!, :create_kkt_system, :DenseCondensedKKTSystem,
    :DenseKKTSystem, :factorize_kkt!, :get_hessian, :get_jacobian, :get_kkt,
    :get_sparse_condensed_ext, :is_inertia_correct, :jtprod!, :kktmul!,
    :num_variables, :regularize_diagonal!, :ScaledSparseKKTSystem,
    :SparseCondensedKKTSystem, :SparseKKTSystem, :SparseUnreducedKKTSystem,
    :SlackEliminatedKKTSystem, :is_dense_kkt,
    # KKT vectors
    :AbstractKKTVector, :dual, :dual_lb, :dual_ub, :full, :primal, :primal_dual,
    :PrimalVector, :slack, :UnreducedKKTVector, :variable,
    # Active bound index sets and the arrays sized by them
    :ActiveOneTo, :ActiveVector, :active_capacity, :active_count, :active_indices, :active_vector,
    :similar_active, :get_nlb, :get_nub,
    # Callbacks
    :AbstractCallback, :AbstractEqualityTreatment, :AbstractFixedVariableTreatment,
    :AbstractUserCallback, :create_array, :create_callback, :create_sparse_fixed_handler,
    :DenseCallback, :EnforceEquality, :eval_cons_callback!, :eval_cons_wrapper!,
    :eval_f_callback, :eval_f_wrapper, :eval_grad_f_callback!, :eval_grad_f_wrapper!,
    :eval_jac_callback!, :eval_jac_wrapper!, :eval_lag_hess_callback!,
    :eval_lag_hess_wrapper!, :hess_sparsity_callback!, :initialize!,
    :jac_sparsity_callback!, :MakeParameter, :n_constraints, :n_variables,
    :NoFixedVariables, :NoUserCallback, :parse_indexes, :RelaxBound, :RelaxEquality,
    :HoldFixed, :HoldEquality, :hold_diagonal!, :hold_steps!, :holds_variables, :holds_slacks,
    :couple_slacks!, :refill_active!, :empty_active, :ActiveRefills, :finish_refills!,
    :set_con_scale_sparse!, :set_jac_scale_sparse!, :set_obj_scale!, :compute_scaling!, :apply_scaling!, :unit_scaling!,
    :SparseCallback, :treat_equality_initialize!, :treat_fixed_variable_initialize!,
    :unpack_cons!, :unpack_x!, :unpack_y!, :unpack_z!, :update_z!,
    # Linear solvers
    :AbstractIterator, :AbstractLinearSolver, :BUNCHKAUFMAN, :default_options, :EVD,
    :factorize!, :factorize_wrapper!, :inertia, :introduce, :is_supported, :LapackOptions,
    :LDLSolver, :LinearFactorization, :LinearSolverException, :LU, :MumpsSolver, :QR,
    :reset!, :RichardsonIterator, :set_block_structure!, :solve_linear_system!, :SolveException,
    :GesddWorkspace, :gesdd!,
    :SyevdWorkspace, :syevd!,
    :SyevrWorkspace, :syevr!,
    # Quasi-Newton
    :AbstractHessian, :AbstractQuasiNewton, :BFGS, :BFGSInitStrategy, :create_quasi_newton,
    :DampedBFGS, :ExactHessian, :QuasiNewtonOptions, :SCALAR1, :SCALAR2, :SCALAR3, :SCALAR4, :CONSTANT,
    :update!,
    # Sparse matrix tools
    :coo_to_csc, :force_lower_triangular!, :SparseMatrixCOO, :transfer!,
    # Interior-point helpers
    :AbstractMadNLPSolver, :adjust_boundary!, :coo_to_csc_values!, :default_sparse_solver,
    :define_solver_accessors, :dual_inf_perturbation!, :finish_aug_solve!, :get_alpha_max,
    :get_alpha_z, :get_average_complementarity, :get_inf_compl, :get_inf_du, :get_inf_pr,
    :get_min_complementarity, :get_sc, :get_sd, :initialize_variable,
    :InvalidNumberException, :MadNLPExecutionStats, :NotEnoughDegreesOfFreedomException,
    :print_ignored_options, :print_init, :print_iter, :print_summary, :reduce_rhs!,
    :reset_bound_dual!, :set_aug_diagonal!, :set_aug_rhs!, :set_initial_bounds!,
    :set_options!, :solve_kkt!, :solve_refine_wrapper!, :SparseWrapperModel, :SubVector,
    :unpack_obj, :update_con_scale_sparse!, :update_x!, :UserCallbackRegular,
    # Status and option values
    :CHOLESKY, :CompactLBFGS, :DEBUG, :DIVERGING_ITERATES, :ERROR,
    :ERROR_IN_STEP_COMPUTATION, :INFEASIBLE_PROBLEM_DETECTED, :INFO, :INITIAL,
    :INTERNAL_ERROR, :INVALID_NUMBER_CONSTRAINTS, :INVALID_NUMBER_DETECTED,
    :INVALID_NUMBER_GRADIENT, :INVALID_NUMBER_HESSIAN_LAGRANGIAN, :INVALID_NUMBER_JACOBIAN,
    :INVALID_NUMBER_OBJECTIVE, :LDL, :LINESEARCH_SUCCEEDED, :MAXIMUM_ITERATIONS_EXCEEDED,
    :MAXIMUM_WALLTIME_EXCEEDED, :NOT_ENOUGH_DEGREES_OF_FREEDOM, :NOTICE, :REGULAR,
    :RESTORATION_FAILED, :RESTORE, :ROBUST, :SEARCH_DIRECTION_BECOMES_TOO_SMALL,
    :SOLVE_SUCCEEDED, :SOLVED_TO_ACCEPTABLE_LEVEL, :Status, :TRACE,
    :UNBOUNDED_PROBLEM_DETECTED, :USER_REQUESTED_STOP, :WARN,
    # Logging
    :var"@debug", :var"@info", :var"@notice", :var"@trace", :var"@warn",
    # Options, counters and timers
    :AbstractOptions, :format_time, :get_level, :get_mu, :get_primary_options,
    :get_status_output, :get_tau, :LogLevels, :MadNLPCounters, :MadNLPLogger, :madsuite,
)

# The getters of the solver fields, `get_x(solver)`; the scratch buffers `_w1` and `_w2` stay internal.
const SOLVER_GETTERS = Tuple(Symbol("get_", f) for f in SOLVER_FIELDS if !startswith(string(f), "_"))

"""
    MadCore.public_names()

Return the names of the public API of MadCore. A package built on MadCore imports them
to use the API without qualification:

```julia
for name in MadCore.public_names()
    @eval import MadCore: \$name
end
```
"""
public_names() = Tuple(unique((PUBLIC_NAMES..., SOLVER_GETTERS..., :public_names)))

# The keyword `public` does not parse on Julia 1.10.
@static if VERSION >= v"1.11"
    eval(Expr(:public, filter(name -> !Base.isexported(@__MODULE__, name), collect(public_names()))...))
end
