module MadNLPCore

import MadCore
for name in MadCore.public_names()
    @eval import MadCore: $name
end
for field in MadCore.SOLVER_FIELDS
    getter, setter = Symbol("get_", field), Symbol("set_", field, "!")
    @eval import MadCore: $getter, $setter
end
import NLPModels
import Base: @kwdef, copyto!, finalize, string
import LinearAlgebra: axpy!, dot, mul!, norm
import MadCore: @phase_region, @timed_region, AbstractDenseKKTSystem, AbstractIterator, is_dense_kkt,
    AbstractUserCallback, BFGS, DampedBFGS, DenseCallback, DenseCondensedKKTSystem,
    DenseKKTSystem, ModelBarrier, NoUserCallback, RichardsonIterator, UserCallbackRestore,
    UserCallbackRobust, blas_num_threads, create_timer, default_dense_solver,
    has_constraints, is_dense_callback, is_valid, mul_hess_blk!, parse_option,
    set_blas_num_threads, timer_flush!, _now, _reset_regions!, attach_counters!,
    inertia_retry!, get_kkt, input_type, is_inertia, should_regularize_dual, get_iterator,
    # moved to MadCore with the merged reductions of each phase (#736)
    get_theta, get_varphi, get_varphi_d, get_rel_search_norm, get_barrier_term,
    get_convergence_values, get_line_search_values, get_trial_values, get_quality_steps, get_quality_compl,
    get_unscaled_values,
    _copy_meta!, _check_structure, _update_bounds!, _check_bounds, _user_model, _zero_free_multipliers!
import NLPModels: AbstractNLPModel, get_x0, obj
import Printf: @sprintf

export MadNLPSolver, MadNLPOptions, madnlp, AbstractPreset, ShiftedPreset, AugmentedPreset, CondensedPreset
# MadNLPCore also exports what MadCore exports.
for name in names(MadCore)
    (name === :MadCore || !Base.isexported(MadCore, name)) && continue
    @eval import MadCore: $name
    @eval export $name
end

# Version info
version() = string(pkgversion(@__MODULE__))
introduce() = "\033[34mMad\033[31mN\033[32mL\033[35mP\033[0m version v$(version())"

include(joinpath("IPM", "IPM.jl"))

# The public names of MadNLPCore besides its exports: the option values a user passes.
const NLPCORE_PUBLIC_NAMES = (
    :AbstractBarrierUpdate, :AbstractAdaptiveUpdate, :MonotoneUpdate, :LOQOUpdate,
    :QualityFunctionUpdate, :AbstractInertiaCorrector, :InertiaAuto, :InertiaBased,
    :InertiaFree, :InertiaIgnore, :DualInitializeOptions, :DualInitializeLeastSquares,
    :DualInitializeSetZero, :preset_perturbation,
    # the getters of the fields of MadNLPSolver beyond MadCore.SOLVER_FIELDS, but its scratch buffers
    (Symbol("get_", f) for f in NLP_SOLVER_FIELDS if !startswith(string(f), "_"))...,
)
# Declared public, with the public names of MadCore it imports, so that `MadNLPCore.name`
# raises no warning in the REPL. The keyword `public` does not parse on Julia 1.10.
@static if VERSION >= v"1.11"
    eval(Expr(:public, filter(n -> !Base.isexported(@__MODULE__, n), [NLPCORE_PUBLIC_NAMES..., MadCore.public_names()...])...))
end
# The names a GPU front-end package re-exports: the exports and the public names of MadNLPCore.
# Listed explicitly because `names` includes public names only on Julia 1.11 and later.
reexported_names() = Tuple(unique(Symbol[
    filter(!=(:MadNLPCore), names(@__MODULE__))..., NLPCORE_PUBLIC_NAMES..., MadCore.public_names()...,
]))
include("precompile_models.jl")

madsuite(::Val{:madnlp}, args...; kwargs...) = madnlp(args...; kwargs...)

end # module
