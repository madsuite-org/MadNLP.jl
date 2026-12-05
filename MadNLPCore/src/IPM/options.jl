# Options of the filter line-search interior-point method

get_tolerance(::Type{T},::Type{KKT}) where {T, KKT} = 10^round(log10(eps(T))/2)
get_tolerance(::Type{T},::Type{SparseCondensedKKTSystem}) where T = 10^(round(log10(eps(T))/2))


# Convert a barrier update built with another float type (e.g. `MonotoneUpdate()`,
# which defaults to Float64) to the precision of the solver.
function parse_option(::Type{AbstractBarrierUpdate{T}}, barrier::AbstractBarrierUpdate) where T
    B = Base.typename(typeof(barrier)).wrapper
    fields = (getfield(barrier, k) for k in fieldnames(typeof(barrier)))
    return try
        B{T}(fields...)
    catch
        error("[options] The barrier update $(typeof(barrier)) cannot be converted to precision $T.\n"*
              "Please instantiate it with the precision of the model, e.g. $(nameof(B)){$T}().")
    end
end

"""
    AbstractPreset

A set of options chosen together for a sparse model, given as a type: `madnlp(nlp; preset =
ShiftedPreset)`. The preset also chooses the options of the linear solver, through
`default_options(nlp, preset, kkt_system, linear_solver)`. Options given explicitly take
precedence over those of the preset.
"""
abstract type AbstractPreset end

"""
    ShiftedPreset

The default preset on a GPU: the augmented KKT system factorized LDLᵀ with small
pivots bounded, after Ruiz scaling and with a dual shift (both 1e-10 in `Float64`, see
[`preset_perturbation`](@ref MadNLPCore.preset_perturbation)), each solve refined by GMRES on the
unshifted system, with the quality-function barrier rule (`QualityFunctionUpdate(sigma_max = 2,
mu_decrease_max = 10, mu_min = 1e-3 tol)`) and slack reset. On the host the factorization is CHOLMOD's (MUMPS without
Julia's GPL libraries), on an NVIDIA GPU cuDSS's; GMRES needs the Krylov package, without which a
solve is refined by Richardson iterations. The options beyond the linear solver apply to
`SparseKKTSystem` only. On AMD, Intel and Apple GPUs the factorization is SparseDirectSolver.jl's
LDLᵀ with diagonal pivoting inside each front, after matching, with the same pivot bound and two
steps of iterative refinement in the solver.
"""
struct ShiftedPreset <: AbstractPreset end

"""
    AugmentedPreset

The default preset on the host: the augmented KKT system with the default sparse linear
solver, its default options and the monotone barrier rule.
"""
struct AugmentedPreset <: AbstractPreset end

"""
    CondensedPreset

The condensed KKT system (`SparseCondensedKKTSystem`) with the equality constraints enforced and
condensed through a dual shift δ (`equality_shift`, 1e-8 in `Float64`): the multiplier of an
equality row is eliminated with the weight 1 / (δ - Σd), so the condensed matrix is positive
definite and is factorized by Cholesky (cuDSS on an NVIDIA GPU, SparseDirectSolver.jl on AMD, Intel and Apple
GPUs, CHOLMOD on the host) without
pivoting, after Ruiz equilibration (`kkt_scaler = RuizScaler()`), with the quality-function barrier
rule of [`ShiftedPreset`](@ref) and Richardson refinement on the unshifted system. When the factorization reports a wrong inertia, it is retried
with a larger shift before the Hessian is perturbed (`equality_shift_retry`). A model whose
condensed matrix would be dense or far larger than the augmented one (a Jacobian row with more than
`dense_row_abs` nonzeros and more than `dense_row_rel` times the number of variables, or rows whose
squared nonzero counts add up to more than `dense_fill_rel` times the size of the augmented matrix)
is solved with [`ShiftedPreset`](@ref) instead; `dense_row_fallback = false` keeps this preset.
"""
struct CondensedPreset <: AbstractPreset end

# The KKT system of a sparse model under a preset, when `kkt_system` is not given.
preset_kkt_system(::Type{<:AbstractPreset}) = SparseKKTSystem
preset_kkt_system(::Type{CondensedPreset}) = SparseCondensedKKTSystem

# The host default; the GPU option preset (MadNLPCoreGPUExt) makes it ShiftedPreset on GPU models.
default_preset(nlp) = AugmentedPreset

# The linear solver of the shifted preset on the host: the default sparse one, unless a package
# with an LDLᵀ factorization that bounds small pivots provides one (MadNLP: CHOLMOD).
shifted_sparse_solver(nlp) = default_sparse_solver(nlp)

const SHIFTED_SIGMA_MAX = 2.0
# under ShiftedPreset the barrier parameter decreases at most tenfold per iteration
const SHIFTED_MU_DECREASE_MAX = 10.0
const SHIFTED_MU_MIN_RATIO = 1.0e-3

"""
    preset_perturbation(T)

The dual shift of [`ShiftedPreset`](@ref) and the pivot bound of its LDLᵀ factorization, in
precision `T`: 1e-10 in `Float64`; the equality shift of [`CondensedPreset`](@ref) is 100 times
it. In another precision it is scaled by `(eps(T) / eps(Float64))^(5/8)`, which keeps it at about
the same place, on a logarithmic scale, between the unit roundoff and 1 (about 3e-5 in `Float32`).
"""
preset_perturbation(::Type{T}) where {T} =
    T(1.0e-10 * exp2(5 * (exponent(eps(T)) - exponent(eps(Float64))) / 8))

# The rule of CondensedPreset's fallback to ShiftedPreset (load_options). The condensed matrix holds
# the outer product of every Jacobian row, so a row with more than dense_row_abs nonzeros and more
# than dense_row_rel times the number of variables turns it dense, and rows whose squared nonzero
# counts add up to more than dense_fill_rel times the size of the augmented matrix (nnz(H) + nnz(J)
# + n) make it far larger than the system it replaces (YATP1CNE: 350 nonzeros per row over 123,200
# rows, a factor CHOLMOD refuses; the A2N family: 37 million nonzeros, 25 s per factorization).
# TODO: both rules are stopgaps for how Jᵀ D J is formed and factorized; a better formation of the
# condensed matrix may make them unnecessary (Sungho, 2026-11-16).
function has_dense_rows(nlp, dense_row_abs, dense_row_rel, dense_fill_rel)
    m = MadCore.get_ncon(nlp)
    n = MadCore.get_nvar(nlp)
    m == 0 && return false
    I = similar(MadCore.get_x0(nlp), Int, MadCore.get_nnzj(nlp))
    J = similar(I)
    MadCore.jac_structure!(nlp, I, J)
    cnt = zeros(Int, m)
    for r in Array(I)
        cnt[r] += 1
    end
    any(c -> c > dense_row_abs && c > dense_row_rel * n, cnt) && return true
    fill = sum(c -> c * c, cnt)
    return fill > dense_fill_rel * (MadCore.get_nnzh(nlp) + MadCore.get_nnzj(nlp) + n)
end

# The options of a preset beyond the KKT system and the linear solver. ShiftedPreset and
# CondensedPreset share the quality-function barrier rule and Ruiz equilibration of the factorized
# matrix; each adds what its KKT system needs.
preset_options(::Type{<:AbstractPreset}, ::Type{T}, kkt_system, tol) where {T} = (;)
shared_preset_options(::Type{T}, tol) where {T} = (;
    barrier = QualityFunctionUpdate{T}(sigma_max = T(SHIFTED_SIGMA_MAX), mu_decrease_max = T(SHIFTED_MU_DECREASE_MAX), mu_min = T(SHIFTED_MU_MIN_RATIO) * tol),
    kkt_scaler = RuizScaler(),
)
function preset_options(::Type{CondensedPreset}, ::Type{T}, kkt_system, tol) where {T}
    kkt_system == SparseCondensedKKTSystem || return (;)
    return (;
        shared_preset_options(T, tol)...,
        equality_treatment = EnforceEquality, fixed_variable_treatment = MakeParameter,
        dual_initialization_method = DualInitializeLeastSquares,
    )
end
function preset_options(::Type{ShiftedPreset}, ::Type{T}, kkt_system, tol) where {T}
    kkt_system == SparseKKTSystem || return (;)
    shifted = (; shared_preset_options(T, tol)..., slack_reset = true, dual_shift = preset_perturbation(T))
    # GMRES refinement where the Krylov package is loaded (MadNLP loads it)
    return Base.get_extension(MadCore, :MadCoreKrylovExt) === nothing ? shifted : merge(shifted, (; iterator = KrylovIterator))
end

"""
    default_options(nlp, preset, kkt_system, linear_solver)

The options of `linear_solver` for the KKT system `kkt_system` of `nlp` under `preset`, which
`load_options` reads. Falls back to `default_options(nlp, kkt_system, linear_solver)`, where the
options follow the matrix: the condensed system (`SparseCondensedKKTSystem`) is positive definite and
factorized by Cholesky under any preset. Packages specialize it per preset only where the preset
changes the factorization of the same matrix: the pivot-bounded LDLᵀ of `ShiftedPreset` and the
pivoting LDLᵀ of `AugmentedPreset` on the augmented system (MadNLP for CHOLMOD, cuMadNLP for cuDSS,
the GPU extension of MadNLPCore for SparseDirectSolver.jl).
"""
default_options(nlp::AbstractNLPModel, ::Type{<:AbstractPreset}, kkt_system, linear_solver) =
    default_options(nlp, kkt_system, linear_solver)


"""
Option | Default Value | Description
:--- | :--- | :---
||
__Primary options__||
||
tol                            | 1e-8                 | termination tolerance on KKT residual
callback                       | [`SparseCallback`](@ref) | type of callback (`SparseCallback` or `DenseCallback`)
kkt\\_system                   | [`SparseKKTSystem`](@ref) | type of primal-dual KKT system
linear\\_solver                | `DummySolver` (`MumpsSolver` with MadNLP) | linear solver used for solving primal-dual KKT system; `CHOLMODSolver` under `ShiftedPreset` with MadNLP
preset                         | [`AugmentedPreset`](@ref) | set of options chosen together for a sparse model (an `AbstractPreset`): `AugmentedPreset`, `ShiftedPreset` (the default on a GPU) or `CondensedPreset`; options given explicitly take precedence
dense\\_row\\_fallback           | `true`               | under `CondensedPreset`, solve a model whose condensed matrix would be dense or far larger than the augmented one (`dense_row_abs`, `dense_row_rel`, `dense_fill_rel`) with `ShiftedPreset`
||
__General options__||
||
rethrow\\_error                | true                 | rethrow any error encountered during the algorithm
disable\\_garbage\\_collector  | false                | disable garbage collector in MadNLP
blas\\_num\\_threads           | 1                    | number of threads to use in the BLAS backend
iterator                       | `RichardsonIterator` | iterative refinement method used to solve the KKT system; `KrylovIterator` under `ShiftedPreset` where Krylov is loaded
intermediate\\_callback        | `NoUserCallback()`   | intermediate callback called at each IPM iteration
kkt\\_options                  | `Dict{Symbol,Any}()` | additional options passed to `create_kkt_system`
kkt\\_scaler                   | `NoScaler()`         | scaling of the matrix factorized by a sparse KKT system (an `AbstractScaler`); `RuizScaler()` under `ShiftedPreset` and `CondensedPreset`
primal\\_shift                 | 0.0                  | shift added to the primal diagonal of the matrix factorized by a sparse KKT system
dual\\_shift                   | 0.0                  | shift subtracted from the dual diagonal of the matrix factorized by a sparse KKT system; `preset_perturbation(T)` (1e-10 in `Float64`) under `ShiftedPreset`
kkt\\_ordering                 | `DefaultOrdering()`  | fill-reducing permutation of the matrix factorized by a sparse KKT system, which replaces the ordering of the linear solver (an `AbstractOrdering`): `DefaultOrdering()` leaves the ordering to the linear solver, `MetisOrdering()` with Metis loaded, `AMDOrdering()` with AMD loaded
equality\\_shift               | 1e-8                 | shift δ of the equality rows condensed by `SparseCondensedKKTSystem` (weight 1 / (δ - Σd)); 100 `preset_perturbation(T)` (1e-8 in `Float64`)
equality\\_shift\\_retry         | `true`               | on a wrong inertia, retry the condensed factorization with a hundredfold larger equality shift (at most twice) before the Hessian is perturbed
equality\\_shift\\_retry\\_on\\_refinement | `false` | also retry when the refinement fails on a factorization of the right inertia
equality\\_shift\\_max           | 1e-4                 | the largest equality shift a retry may reach; 1e6 `preset_perturbation(T)` (1e-4 in `Float64`), so that it scales with the shift in another precision
equality\\_shift\\_retry\\_factor | 100.0              | a retry multiplies the equality shift by this factor
equality\\_shift\\_retry\\_count  | 2                  | retries per step
equality\\_shift\\_retry\\_refinement | 3              | a retried factorization gets this many times the refinement steps
equality\\_shift\\_retry\\_backoff | 64                | after consecutive steps whose retries failed, no retry for 2, 4, 8, ... iterations, at most this many
equality\\_shift\\_watchdog\\_window | 20               | every this many iterations, the watchdog checks that the primal infeasibility, when above the tolerance and retries were used, fell below `equality_shift_watchdog_ratio` times its value at the start of the window
equality\\_shift\\_watchdog\\_hold | 100               | iterations without a retry after the watchdog fires
equality\\_shift\\_watchdog\\_ratio | 0.5               | see `equality_shift_watchdog_window`
dense\\_row\\_abs                | 512                  | a Jacobian row with more than this many nonzeros and more than `dense_row_rel` times the number of variables is dense: `CondensedPreset` solves the model with `ShiftedPreset` instead (`dense_row_fallback`)
dense\\_row\\_rel                | 0.1                  | see `dense_row_abs`
dense\\_fill\\_rel               | 20                   | when the squared nonzero counts of the Jacobian rows add up to more than this many times the size of the augmented matrix (nnz(H) + nnz(J) + n), the condensed matrix is far larger than it: `CondensedPreset` solves the model with `ShiftedPreset` instead
__Output options__||
||
output\\_file                  | `""`                 | if not `""`, the output log is teed to the file at this path
print\\_level                  | INFO                 | verbosity level in MadNLP
file\\_print\\_level           | INFO                 | verbosity level in file output
||
__Termination options__||
||
max\\_iter                     | 3000                 | maximum number of interior-point iterations
max\\_wall\\_time               | 1e6                  | maximum wall time in seconds
acceptable\\_tol               | 1e-6                 | acceptable tolerance on KKT residual
acceptable\\_iter              | 15                   | number of acceptable iterates before stopping algorithm
diverging\\_iterates\\_tol     | 1e20                | threshold on KKT residual to declare algorithm as diverging
s\\_max                        | 100.0                | scaling threshold for KKT residual
||
__NLP options__||
||
kappa\\_d                      | 1e-5                 | weight for linear damping term
fixed\\_variable\\_treatment   | [`MakeParameter`](@ref) | treatment for the fixed variables (`MakeParameter` or `RelaxBound`)
equality\\_treatment           | [`EnforceEquality`](@ref) | treatment for the equality constraints (`EnforceEquality` or `RelaxEquality`)
bound\\_relax\\_factor         | 1e-8                 | factor for initial relaxation of bounds
jacobian\\_constant            | false                | set to true if the constraints are linear.
hessian\\_constant             | false                | set to true if the problem is linear or quadratic
hessian\\_approximation        | `ExactHessian` | method used to approximate the Hessian
quasi\\_newton\\_options       | QuasiNewtonOptions() | options for quasi-Newton algorithm
inertia\\_correction\\_method  | InertiaAuto          | inertia correction mechanism
inertia\\_free\\_tol           | 0.0                  | tolerance for inertia free method
default\\_primal\\_regularization | 0.0 | default regularization for primal variable blocks in the KKT system
default\\_dual\\_regularization   | 0.0 | default regularization for dual variable blocks in the KKT system
||
__Initialization__||
||
dual\\_initialized             | false                | specify if dual initial point is available
dual\\_initialization\\_method | DualInitializeLeastSquares | method to compute the initial dual multipliers
constr\\_mult\\_init\\_max     | 1e3                  | maximum allowable value in initial dual multipliers
bound\\_mult\\_init\\_val     | 1.0                  | initial value of the bound multipliers zl, zu
bound\\_push                   | 1e-2                 | minimum absolute distance from the initial point to bound
bound\\_fac                    | 1e-2                 | minimum relative distance from the initial point to bound
nlp\\_scaling                  | true                 | scale nonlinear program
nlp\\_scaling\\_max\\_gradient | 100.0                | maximum gradient after NLP scaling
||
__Hessian perturbation__||
||
min\\_hessian\\_perturbation       | 1e-20                | smallest perturbation of Hessian block in inertia correction
first\\_hessian\\_perturbation     | 1e-4                 | first value tried in inertia correction
max\\_hessian\\_perturbation       | 1e20                 | largest perturbation of Hessian block in inertia correction
perturb\\_inc\\_fact\\_first       | 1e2                  | increase factor for primal perturbation for very first perturbation
perturb\\_inc\\_fact               | 8.                   | increase factor for primal perturbation
perturb\\_dec\\_fact               | 1/3                  | decrease factor for primal perturbation
jacobian\\_regularization\\_exponent | 1/4                | exponent for mu in the regularization of rank-deficient Jacobian
jacobian\\_regularization\\_value  | 1e-8                 | size of regularization for rank-deficient Jacobian
||
slack\\_reset                   | `false`              | in the regular phase, move the slacks onto the constraints after an accepted step, if every original row holds to `slack_reset_tol`; `true` under `ShiftedPreset`
slack\\_reset\\_tol             | 1e-6                 | violation of the original rows allowed for the slack reset
watchdog                      | `true`               | watchdog line search: after `watchdog_shortened_iter_trigger` consecutive shortened steps, take up to `watchdog_trial_iter_max` full steps and roll back if they make no progress
watchdog\\_shortened\\_iter\\_trigger | 10            | consecutive shortened steps that start the watchdog
watchdog\\_trial\\_iter\\_max    | 3                    | full steps the watchdog tries before rolling back
||
__Feasible restoration__||
||
soft\\_resto\\_pderror\\_reduction\\_factor | 0.9999          | required reduction in primal-dual error in the soft restoration phase
required\\_infeasibility\\_reduction        | 0.9             | required reduction of infeasibility before leaving restoration phase
feasibility\\_fallback       | `true`               | after a failure exit (a failed restoration phase or line search, a detected local infeasibility, diverging iterates), retry by projected gradient descent on the constraint violation, from where restoration started or from the current point; at most 3 times per solve
feasibility\\_fallback\\_max\\_iter | 10000     | iteration limit of the fallback
feasibility\\_fallback\\_reduction | 1e-2         | the fallback stops once the constraint violation falls by this factor
feasibility\\_fallback\\_method | `:gradient`         | `:gradient` for projected gradient descent, `:gauss_newton` for Gauss-Newton steps solved by CGLS, with Jacobian products by finite differences of the constraints and at most 500 iterations
||
__Line search__||
||
obj\\_max\\_inc                | 5.                   | upper bound on the acceptable increase of barrier objective function
max\\_soc                      | 4                    | maximum number of second order correction trial steps at each iteration
alpha\\_min\\_frac             | 0.05                 | safety factor for the minimal step size
s\\_theta                      | 1.1                  | exponent for current constraint violation in the switching rule
s\\_phi                        | 2.3                  | exponent for linear barrier function model in the switching rule
eta\\_phi                      | 1e-4                 | relaxation factor in the Armijo condition
kappa\\_soc                    | 0.99                 | factor in the sufficient reduction rule for second order correction
gamma\\_theta                  | 1e-5                 | relaxation factor in the filter margin for the constraint violation
gamma\\_phi                    | 1e-5                 | relaxation factor in the filter margin for the barrier function
delta                          | 1.0                  | multiplier for constraint violation in the switching rule
kappa\\_sigma                  | 1e10                 | factor limiting the deviation of dual variables from primal estimates
barrier\\_tol\\_factor         | 10.0                 | factor for mu in barrier stop test
rho                            | 1000.0               | value in penalty parameter update formula
||
__Barrier__||
||
barrier                        | [`MonotoneUpdate`](@ref) | algorithm to update barrier parameter; `QualityFunctionUpdate(sigma_max = 2, mu_decrease_max = 10, mu_min = 1e-3 * tol)` under `ShiftedPreset`
tau\\_min                      | 0.99                 | lower bound on fraction-to-the-boundary parameter tau
||
"""
@kwdef mutable struct MadNLPOptions{T} <: AbstractOptions
    # Primary options
    tol::T
    callback::Type
    kkt_system::Type
    linear_solver::Type # any type implementing `create_linear_solver`; see MadCore

    # General options
    rethrow_error::Bool = true
    disable_garbage_collector::Bool = false
    blas_num_threads::Int = 1
    iterator::Type = RichardsonIterator
    intermediate_callback::AbstractUserCallback = NoUserCallback()

    # Output options
    output_file::String = ""
    print_level::LogLevels = INFO
    file_print_level::LogLevels = INFO

    # Termination options
    acceptable_tol::T = 1e-6
    acceptable_iter::Int = 15
    diverging_iterates_tol::T = 1e20
    max_iter::Int = 3000
    max_wall_time::T = 1e6
    s_max::T = 100.

    # NLP options
    kappa_d::T = 1e-5
    fixed_variable_treatment::Type = kkt_system <: SparseCondensedKKTSystem ? RelaxBound : MakeParameter
    equality_treatment::Type = kkt_system <: SparseCondensedKKTSystem ? RelaxEquality : EnforceEquality
    bound_relax_factor::T = 1e-8
    jacobian_constant::Bool = false
    hessian_constant::Bool = false
    hessian_approximation::Type = ExactHessian
    quasi_newton_options::QuasiNewtonOptions{T} = QuasiNewtonOptions{T}()
    inertia_correction_method::Type = InertiaAuto
    inertia_free_tol::T = 0.
    default_primal_regularization::T = 0.
    default_dual_regularization::T = 0.
    # scaling and diagonal shifts of the matrix factorized by a sparse KKT system; the
    # iterative refinement works with the unscaled, unshifted system
    kkt_scaler::AbstractScaler = NoScaler()
    primal_shift::T = 0.
    dual_shift::T = 0.
    # fill-reducing permutation of the matrix factorized by a sparse KKT system, handed to the
    # linear solver as its pivot order
    kkt_ordering::AbstractOrdering = DefaultOrdering()
    # the shift δ of the equality rows that SparseCondensedKKTSystem condenses (weight 1 / (δ - Σd)):
    # 100 preset_perturbation(T), 1e-8 in Float64
    equality_shift::T = 100 * preset_perturbation(T)
    # wrong inertia: retry the condensed factorization with a hundredfold larger equality shift before
    # the Hessian is perturbed (SparseCondensedKKTSystem)
    equality_shift_retry::Bool = true
    # the retry also follows a failed refinement on a factorization of the right inertia (true), or a
    # factorization of the wrong inertia only (false)
    equality_shift_retry_on_refinement::Bool = false
    # a retry multiplies the shift by this factor, at most this many times per step, up to this shift
    equality_shift_retry_factor::T = 100.
    equality_shift_retry_count::Int = 2
    # 1e6 preset_perturbation(T), 1e-4 in Float64: it scales with the shift in another precision
    equality_shift_max::T = 1.0e6 * preset_perturbation(T)
    # a retried factorization gets this many times the refinement steps
    equality_shift_retry_refinement::Int = 3
    # InertiaNegativeCurvature* correctors: curvature threshold τ (pᵀKp ≤ -τ pᵀMp), shortest step as a
    # fraction of the regularized step, CG steps, and no curvature steps once μ < npc_mu_min
    npc_curvature_tol::T = 1e-2
    npc_min_length_fraction::T = 1e-2
    npc_cg_max_iter::Int = 50
    npc_mu_min::T = 0.0
    npc_in_restoration::Bool = false   # negative-curvature steps also in the restoration phase
    npc_radius_factor::T = 1.0         # InertiaLDLSteihaug: Δ = npc_radius_factor ‖M⁻¹b‖_M (initial, then adapted)
    npc_adaptive_radius::Bool = true   # grow Δ after a full boundary/curvature step, shrink it after a cut one
    npc_fallback_streak::Int = 3       # after this many boundary/curvature stops in a row, one δ_w step
    npc_max_neg_fraction::T = 0.05     # more negative pivots than max(npc_max_neg, this fraction of n): δ_w step
    npc_max_neg::Int = 10
    # InertiaLDLSteihaug, the duals of a truncated step (boundary, curvature, iteration limit):
    # :recover (the condensed back-substitution), :fixed (multipliers and bound duals unchanged, the
    # slacks along J dx) or :lsq (multipliers by least squares on the first block row)
    npc_dual_rule::Symbol = :recover
    # InertiaLDLSteihaug, the trust-region subproblem: :steihaug (truncated PCG) or :gltr (Lanczos
    # past negative curvature, the subproblem solved in the Krylov space)
    npc_subproblem::Symbol = :steihaug   # or :gltr, :minares (truncated MinAres), :minares_ls (no trust
    # region: the MinAres step, or the curvature-scaled direction of negative curvature, and the line search
    # sets the length; never a δ_w step, one factorization per iteration but for failed factorizations)
    # :factor: Δ = radius ‖M⁻¹b‖_M each iteration; :tr: an absolute Δ carried across iterations,
    # α‖x‖_M after a boundary/curvature step cut to α by the line search, 2Δ after one taken in full
    npc_radius_rule::Symbol = :factor
    # GLTR: when the line search rejects the full step, re-solve the subproblem in the same Krylov
    # space with Δ halved (no factorization, no product with K) instead of halving the step, up to
    # npc_max_resolves times per iteration; 0 turns it off
    npc_max_resolves::Int = 0
    # :minares_ls: after a curvature step accepted in full, double its primal part while the trial
    # point stays acceptable to the filter and lowers the barrier objective, up to this many times
    npc_forward_max::Int = 0
    # :minares_ls: a detected direction counts as negative curvature only when
    # dᵀKd ≤ -τ dᵀ|diag K|d; otherwise the step is the modified-pivot step (L|D̃|Lᵀ)⁻¹b. 0 disables.
    npc_rel_curvature_tol::T = 0.0
    # the pivot floor of that modified-pivot step (the preconditioner keeps the exact |D|); 0: as M
    npc_flat_floor::T = 0.0
    # one LDLᵀ of K + δI per iteration, δ carried over on the δ_w schedule (first_hessian_perturbation,
    # perturb_inc_fact, perturb_dec_fact): raised after a wrong inertia, lowered after a right one
    npc_carry_shift::Bool = false
    # :reset tries δ = 0 after a right inertia and restarts from the last working δ (Ipopt's order);
    # :decay lowers δ by perturb_dec_fact instead
    npc_carry_rule::Symbol = :decay
    # :decay lowers δ only after this many right inertias in a row
    npc_carry_hold::Int = 1
    # after a wrong inertia, raise δ by this factor (0: perturb_inc_fact; negative: Ipopt's
    # perturb_inc_fact_first until some δ > 0 has given the right inertia, perturb_inc_fact after)
    npc_carry_inc::T = 0.0
    # after a curvature step at δ, the next δ at least δ + 2|dᵀKd/dᵀd| (the detected curvature)
    npc_carry_rq::Bool = false
    # after a right inertia, lower δ only when the line search took its first trial; keep it after
    # backtracking, double it after more than four trials
    npc_carry_alpha::Bool = false
    # with npc_carry_alpha: double δ after more than this many trials (0: never)
    npc_carry_bt_double::Int = 4
    # after a right inertia with the barrier error below this, try δ = 0 next (exact Newton steps
    # near a solution); 0 disables
    npc_carry_reset_tol::T = 0.0
    # after a wrong inertia below the last δ that gave the right one, return to that δ instead of
    # raising by the growth factor (no ratchet from the decay-raise cycle)
    npc_carry_back::Bool = false
    # after a wrong inertia at the carried δ, refactorize at the raised δ up to this many times
    # before taking a curvature step (0: one factorization per iteration)
    npc_carry_retry::Int = 0
    # factorize at δ = 0 first and at the carried δ only after a wrong inertia (≤ 2 per iteration)
    npc_carry_zero_first::Bool = false
    # carry the equality shift of SparseCondensedKKTSystem too (raised before δ on a wrong inertia)
    npc_carry_eq::Bool = false
    # after consecutive steps whose retries failed, no retry for 2, 4, 8, ... iterations, at most this many
    equality_shift_retry_backoff::Int = 64
    # every `window` iterations, if retries were used and the primal infeasibility is above the tolerance
    # and not below `ratio` times its value at the start of the window, no retry for `hold` iterations
    equality_shift_watchdog_window::Int = 20
    equality_shift_watchdog_hold::Int = 100
    equality_shift_watchdog_ratio::T = 0.5
    # a Jacobian row with more than dense_row_abs nonzeros and more than dense_row_rel times the number of
    # variables turns the condensed matrix dense, and rows whose squared nonzero counts add up to more
    # than dense_fill_rel times the size of the augmented matrix make it far larger than that matrix:
    # CondensedPreset solves the model with ShiftedPreset instead (the primary option dense_row_fallback)
    dense_row_abs::Int = 512
    dense_row_rel::T = 0.1
    dense_fill_rel::T = 20.0

    # initialization options
    dual_initialized::Bool = false
    dual_initialization_method::Type = kkt_system <: SparseCondensedKKTSystem ? DualInitializeSetZero : DualInitializeLeastSquares
    constr_mult_init_max::T = 1e3
    bound_mult_init_val::T = 1.0
    bound_push::T = 1e-2
    bound_fac::T = 1e-2
    nlp_scaling::Bool = true
    nlp_scaling_max_gradient::T = 100.

    # Hessian Perturbation
    min_hessian_perturbation::T = 1e-20
    first_hessian_perturbation::T = 1e-4
    max_hessian_perturbation::T = 1e20
    perturb_inc_fact_first::T = 1e2
    perturb_inc_fact::T = 8.
    perturb_dec_fact::T = 1/3
    jacobian_regularization_exponent::T = 1/4
    jacobian_regularization_value::T = 1e-8

    # restoration options
    soft_resto_pderror_reduction_factor::T = 0.9999
    required_infeasibility_reduction::T = 0.9
    feasibility_fallback::Bool = true
    feasibility_fallback_max_iter::Int = 10_000
    feasibility_fallback_reduction::T = 1.0e-2
    feasibility_fallback_method::Symbol = :gradient

    # Line search
    obj_max_inc::T = 5.
    max_soc::Int = 4
    alpha_min_frac::T = 0.05
    s_theta::T = 1.1
    s_phi::T = 2.3
    eta_phi::T = 1e-4
    kappa_soc::T = 0.99
    slack_reset::Bool = false
    slack_reset_tol::T = 1.0e-6
    watchdog::Bool = true
    watchdog_shortened_iter_trigger::Int = 10
    watchdog_trial_iter_max::Int = 3
    gamma_theta::T = 1e-5
    gamma_phi::T = 1e-5
    delta::T = 1
    kappa_sigma::T = 1e10
    barrier_tol_factor::T = 10.
    rho::T = 1000.

    # Barrier
    # mu_min by courtesy of Ipopt
    barrier::AbstractBarrierUpdate{T} = MonotoneUpdate(T(tol), barrier_tol_factor)
    tau_min::T = 0.99

    # KKT system options (passed through to create_kkt_system)
    kkt_options::Dict{Symbol, Any} = Dict{Symbol, Any}()
    preset::Type{<:AbstractPreset} = AugmentedPreset
end


# smart option presets
function MadNLPOptions{T}(
    nlp::AbstractNLPModel{T};
    preset::Type{<:AbstractPreset} = default_preset(nlp),
    dense_callback = is_dense_callback(nlp),
    callback = dense_callback ? DenseCallback : SparseCallback,
    kkt_system = dense_callback ? DenseCondensedKKTSystem : preset_kkt_system(preset),
    linear_solver = dense_callback ? default_dense_solver(nlp) :
        preset <: Union{ShiftedPreset, CondensedPreset} && kkt_system <: Union{SparseKKTSystem, SparseCondensedKKTSystem} ? shifted_sparse_solver(nlp) : default_sparse_solver(nlp),
    tol = get_tolerance(T,kkt_system)
) where {T}
    return options_with_preset(T, preset, tol, callback, kkt_system, linear_solver)
end

# The options of `preset`, with the given tolerance, callback, KKT system and linear solver.
# The preset's options are set on the result rather than splatted into the keyword call: their
# names depend on run-time values (the preset, the KKT system, whether Krylov is loaded), and a
# keyword merge whose names are not known at compile time compiles on every call. No default of
# `MadNLPOptions` reads a field that a preset sets.
function options_with_preset(::Type{T}, preset, tol, callback, kkt_system, linear_solver) where {T}
    opt = MadNLPOptions{T}(; tol, callback, kkt_system, linear_solver, preset)
    for (k, v) in pairs(preset_options(preset, T, kkt_system, tol))
        setfield!(opt, k, convert(fieldtype(typeof(opt), k), v))
    end
    return opt
end

function check_option_sanity(options)
    is_kkt_dense = options.kkt_system <: AbstractDenseKKTSystem || options.kkt_system <: SchurComplementKKTSystem
    is_hess_approx_dense = options.hessian_approximation <: Union{BFGS, DampedBFGS}
    if !(options.feasibility_fallback_method in (:gradient, :gauss_newton))
        error("[options] feasibility_fallback_method must be :gradient or :gauss_newton.")
    end
    if input_type(options.linear_solver) == :csc && is_kkt_dense
        error("[options] Sparse Linear solver is not supported in dense mode.\n"*
              "Please use a dense linear solver or change `kkt_system` ")
    end
    if is_hess_approx_dense && !is_kkt_dense
        error("[options] BFGS and DampedBFGS quasi-Newton approximations\n"*
              "require a dense KKT system (DenseKKTSystem or DenseCondensedKKTSystem).")
    end
end

load_options(nlp::AbstractNLPModel; options...) = load_options(nlp, Dict{Symbol, Any}(options))

# The options as a Dict: compiled once, not for every set of keyword names and value types.
function load_options(nlp::AbstractNLPModel{T,VT}, options::Dict{Symbol, Any}) where {T, VT}

    primary_opt, options = get_primary_options(
        options, (:tol, :linear_solver, :callback, :kkt_system, :preset, :dense_row_fallback),
    )
    dense_row_fallback = pop!(primary_opt, :dense_row_fallback, true)

    # Initiate interior-point options
    opt_ipm = MadNLPOptions{T}(nlp; primary_opt...)
    linear_solver_options = set_options!(opt_ipm, options)
    # CondensedPreset falls back to ShiftedPreset on a model whose condensed matrix would be dense or
    # far larger than the augmented one: the options are rebuilt under that preset
    if dense_row_fallback && opt_ipm.preset === CondensedPreset &&
            has_dense_rows(nlp, opt_ipm.dense_row_abs, opt_ipm.dense_row_rel, opt_ipm.dense_fill_rel)
        primary_opt[:preset] = ShiftedPreset
        opt_ipm = MadNLPOptions{T}(nlp; primary_opt...)
        linear_solver_options = set_options!(opt_ipm, options)
    end

    check_option_sanity(opt_ipm)
    # Initiate linear-solver options
    opt_linear_solver = default_options(nlp, opt_ipm.preset, opt_ipm.kkt_system, opt_ipm.linear_solver)
    iterator_options = set_options!(opt_linear_solver, linear_solver_options)
    # Initiate iterator options
    opt_iterator = default_options(opt_ipm.iterator, opt_ipm.tol)
    remaining_options = set_options!(opt_iterator, iterator_options)

    # Initiate logger
    logger = MadNLPLogger(
        print_level=opt_ipm.print_level,
        file_print_level=opt_ipm.file_print_level,
        file = opt_ipm.output_file == "" ? nothing : open(opt_ipm.output_file,"w+"),
    )
    @trace(logger,"Logger is initialized.")

    # Print remaining options (unsupported)
    if !isempty(remaining_options)
        print_ignored_options(logger, remaining_options)
    end
    return (
        interior_point=opt_ipm,
        linear_solver=opt_linear_solver,
        iterative_refinement=opt_iterator,
        logger=logger,
        intermediate_callback=opt_ipm.intermediate_callback,
    )
end


# The options `kkt_scaler`, `primal_shift`, `dual_shift` and `kkt_ordering` that differ from their defaults, as
# keyword arguments of `create_kkt_system`; a KKT system that does not take them is unaffected
# as long as they are left at their defaults.
function factorization_options(opt)
    kw = (;)
    opt.kkt_scaler isa NoScaler || (kw = merge(kw, (; kkt_scaler = opt.kkt_scaler)))
    iszero(opt.primal_shift) || (kw = merge(kw, (; primal_shift = opt.primal_shift)))
    iszero(opt.dual_shift) || (kw = merge(kw, (; dual_shift = opt.dual_shift)))
    opt.kkt_ordering isa DefaultOrdering || (kw = merge(kw, (; kkt_ordering = opt.kkt_ordering)))
    # the equality-shift options belong to SparseCondensedKKTSystem; another KKT system (the dense-row
    # fallback to ShiftedPreset) does not take them
    opt.kkt_system <: SparseCondensedKKTSystem || return kw
    return merge(kw, (;
        equality_shift = Float64(opt.equality_shift), equality_shift_retry = opt.equality_shift_retry,
        equality_shift_retry_factor = Float64(opt.equality_shift_retry_factor), equality_shift_retry_count = opt.equality_shift_retry_count,
        equality_shift_max = Float64(opt.equality_shift_max), equality_shift_retry_backoff = opt.equality_shift_retry_backoff,
        equality_shift_watchdog_window = opt.equality_shift_watchdog_window, equality_shift_watchdog_hold = opt.equality_shift_watchdog_hold,
        equality_shift_watchdog_ratio = Float64(opt.equality_shift_watchdog_ratio),
    ))
end
