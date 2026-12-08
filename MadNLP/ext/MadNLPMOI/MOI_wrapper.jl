"""
    Optimizer()

Create a new MadNLP optimizer. The default automatic-differentiation backend is
`MOI.Nonlinear.SparseReverseMode()`. Set `MOI.AutomaticDifferentiationBackend()`
before adding model data if the new backend uses a different model type.
"""
mutable struct Optimizer <: MOI.AbstractOptimizer
    solver::Union{Nothing,MadNLP.MadNLPSolver}
    nlp::Union{Nothing,NLPModels.AbstractNLPModel}
    result::Union{Nothing,MadNLP.MadNLPExecutionStats{Float64}}

    name::String
    invalid_model::Bool
    silent::Bool
    options::Dict{Symbol,Any}
    solve_time::Float64
    solve_iterations::Int

    model::MOI.ModelLike
    variable_primal_start::Vector{Union{Nothing,Float64}}
    variable_names::Dict{MOI.VariableIndex, String}
    constraint_names::Dict{MOI.ConstraintIndex, String}
    name_to_variable::Union{Nothing, Dict{String, Union{Nothing, MOI.VariableIndex}}}
    name_to_constraint_index::Union{Nothing, Dict{String, Union{Nothing, MOI.ConstraintIndex}}}

    ad_backend::MOI.Nonlinear.AbstractAutomaticDifferentiation
    has_only_linear_constraints::Bool
    objective_type::Type
end

function Optimizer(; kwargs...)
    option_dict = Dict{Symbol, Any}()
    for (name, value) in kwargs
        option_dict[name] = value
    end
    backend = MOI.Nonlinear.SparseReverseMode()
    return Optimizer(
        nothing,
        nothing,
        nothing,
        "",
        false,
        false,
        option_dict,
        NaN,
        0,
        MOI.Nonlinear.model(backend),
        Union{Nothing,Float64}[],
        Dict{MOI.VariableIndex, String}(),
        Dict{MOI.ConstraintIndex, String}(),
        nothing,
        nothing,
        backend,
        true,
        MOI.ScalarAffineFunction{Float64},
    )
end

MOI.get(::Optimizer, ::MOI.SolverVersion) = MadNLP.version()

function MOI.empty!(model::Optimizer)
    model.solver = nothing
    model.nlp = nothing
    model.result = nothing
    model.invalid_model = false
    model.solve_time = NaN
    model.solve_iterations = 0
    MOI.empty!(model.model)
    empty!(model.variable_primal_start)
    empty!(model.variable_names)
    empty!(model.constraint_names)
    model.name_to_variable = nothing
    model.name_to_constraint_index = nothing
    model.has_only_linear_constraints = true
    model.objective_type = MOI.ScalarAffineFunction{Float64}
    return
end

function MOI.is_empty(model::Optimizer)
    return MOI.is_empty(model.model)
end

function MOI.supports_incremental_interface(model::Optimizer)
    return MOI.supports_incremental_interface(model.model)
end

function MOI.copy_to(model::Optimizer, src::MOI.ModelLike)
    return MOI.Utilities.default_copy_to(model, src)
end

MOI.get(::Optimizer, ::MOI.SolverName) = "MadNLP"

function MOI.supports_add_constrained_variable(model::Optimizer, S::Type{MOI.Parameter{Float64}})
    return MOI.supports_add_constrained_variable(model.model, S)
end

function MOI.add_constrained_variable(model::Optimizer, set::MOI.Parameter{Float64})
    result = MOI.add_constrained_variable(model.model, set)
    model.solver = nothing
    return result
end

function MOI.supports_constraint(
        model::Optimizer,
        F::Type{<:MOI.AbstractFunction},
        S::Type{<:MOI.AbstractSet},
)
    return MOI.supports_constraint(model.model, F, S)
end

function MOI.get(model::Optimizer, attr::MOI.AbstractModelAttribute)
    return MOI.get(model.model, attr)
end

### MOI.Name

MOI.supports(::Optimizer, ::MOI.Name) = true

function MOI.set(model::Optimizer, ::MOI.Name, value::String)
    model.name = value
    return
end

MOI.get(model::Optimizer, ::MOI.Name) = model.name

### MOI.Silent

MOI.supports(::Optimizer, ::MOI.Silent) = true

function MOI.set(model::Optimizer, ::MOI.Silent, value)
    model.silent = value
    return
end

MOI.get(model::Optimizer, ::MOI.Silent) = model.silent

### MOI.TimeLimitSec

MOI.supports(::Optimizer, ::MOI.TimeLimitSec) = true

function MOI.set(model::Optimizer, ::MOI.TimeLimitSec, value::Real)
    MOI.set(model, MOI.RawOptimizerAttribute("max_cpu_time"), Float64(value))
    return
end

function MOI.set(model::Optimizer, ::MOI.TimeLimitSec, ::Nothing)
    delete!(model.options, :max_cpu_time)
    return
end

function MOI.get(model::Optimizer, ::MOI.TimeLimitSec)
    return get(model.options, :max_cpu_time, nothing)
end

### MOI.RawOptimizerAttribute

MOI.supports(::Optimizer, ::MOI.RawOptimizerAttribute) = true

function MOI.set(model::Optimizer, p::MOI.RawOptimizerAttribute, value)
    model.options[Symbol(p.name)] = value
    # No need to reset model.solver because this gets handled in optimize!.
    return
end

function MOI.get(model::Optimizer, p::MOI.RawOptimizerAttribute)
    if !haskey(model.options, p.name)
        msg = "RawOptimizerAttribute with name $(p.name) is not set."
        throw(MOI.GetAttributeNotAllowed(p, msg))
    end
    return model.options[p.name]
end

### Variables

"""
    column(x::MOI.VariableIndex)

Return the column associated with a variable.
"""
column(x::MOI.VariableIndex) = x.value

function MOI.add_variable(model::Optimizer)
    x = MOI.add_variable(model.model)
    push!(model.variable_primal_start, nothing)
    model.solver = nothing
    return x
end

function MOI.is_valid(
        model::Optimizer,
        index::Union{MOI.VariableIndex, MOI.ConstraintIndex},
    )
    return MOI.is_valid(model.model, index)
end

function MOI.get(model::Optimizer, attr::MOI.AbstractConstraintAttribute, ci::MOI.ConstraintIndex)
    return MOI.get(model.model, attr, ci)
end

_is_linear(F::Type) = F <: Union{MOI.VariableIndex, MOI.ScalarAffineFunction}

function MOI.add_constraint(model::Optimizer, f::MOI.AbstractFunction, set::MOI.AbstractSet)
    ci = MOI.add_constraint(model.model, f, set)
    model.has_only_linear_constraints &= _is_linear(typeof(f))
    model.solver = nothing
    return ci
end

function MOI.delete(model::Optimizer, ci::MOI.ConstraintIndex{MOI.VariableIndex})
    MOI.delete(model.model, ci)
    model.solver = nothing
    return
end

function MOI.set(model::Optimizer, attr::MOI.ConstraintSet, ci::MOI.ConstraintIndex{F, S}, set::S) where {F, S}
    MOI.set(model.model, attr, ci, set)
    model.solver = nothing
    return
end

function MOI.supports(
        model::Optimizer,
        attr::Union{MOI.ConstraintDualStart, MOI.LagrangeMultiplierStart},
        CI::Type{<:MOI.ConstraintIndex},
)
    return MOI.supports(model.model, attr, CI)
end

function MOI.get(
    model::Optimizer,
        attr::Union{MOI.ConstraintDualStart, MOI.LagrangeMultiplierStart},
        ci::MOI.ConstraintIndex,
)
    MOI.throw_if_not_valid(model, ci)
    return MOI.get(model.model, attr, ci)
end

function MOI.set(
    model::Optimizer,
        attr::Union{MOI.ConstraintDualStart, MOI.LagrangeMultiplierStart},
        ci::MOI.ConstraintIndex,
        value,
)
    MOI.throw_if_not_valid(model, ci)
    MOI.set(model.model, attr, ci, value)
    return
end

function MOI.supports(model::Optimizer, attr::MOI.UserDefinedFunction)
    return MOI.supports(model.model, attr)
end

function MOI.set(model::Optimizer, attr::MOI.UserDefinedFunction, value)
    return MOI.set(model.model, attr, value)
end

function MOI.get(model::Optimizer, attr::MOI.ListOfSupportedNonlinearOperators)
    return MOI.get(model.model, attr)
end

function _is_parameter(model::Optimizer, vi::MOI.VariableIndex)
    ci = MOI.ConstraintIndex{MOI.VariableIndex, MOI.Parameter{Float64}}(vi.value)
    return MOI.is_valid(model.model, ci)
end

### MOI.VariablePrimalStart

function MOI.supports(
    ::Optimizer,
    ::MOI.VariablePrimalStart,
    ::Type{MOI.VariableIndex},
)
    return true
end

function MOI.get(
    model::Optimizer,
    attr::MOI.VariablePrimalStart,
    vi::MOI.VariableIndex,
)
    if _is_parameter(model, vi)
        throw(MOI.GetAttributeNotAllowed(attr, "Variable is a Parameter"))
    end
    MOI.throw_if_not_valid(model, vi)
    return model.variable_primal_start[column(vi)]
end

function MOI.set(
    model::Optimizer,
    attr::MOI.VariablePrimalStart,
    vi::MOI.VariableIndex,
    value::Union{Real,Nothing},
)
    if _is_parameter(model, vi)
        throw(MOI.SetAttributeNotAllowed(attr, "Variable is a Parameter"))
    end
    MOI.throw_if_not_valid(model, vi)
    model.variable_primal_start[column(vi)] = value
    return
end

### MOI.VariableName

MOI.supports(::Optimizer, ::MOI.VariableName, ::Type{MOI.VariableIndex}) = true

function MOI.set(
        model::Optimizer,
        ::MOI.VariableName,
        vi::MOI.VariableIndex,
        name::String,
    )
    MOI.throw_if_not_valid(model, vi)
    if isempty(name)
        delete!(model.variable_names, vi)
    else
        model.variable_names[vi] = name
    end
    # Names are non-numeric metadata: do not invalidate the NLP, only the
    # lazily-built reverse lookup.
    model.name_to_variable = nothing
    return
end

function MOI.get(model::Optimizer, ::MOI.VariableName, vi::MOI.VariableIndex)
    MOI.throw_if_not_valid(model, vi)
    return get(model.variable_names, vi, "")
end

function MOI.get(model::Optimizer, ::Type{MOI.VariableIndex}, name::String)
    if model.name_to_variable === nothing
        _rebuild_name_to_variable(model)
    end
    if haskey(model.name_to_variable, name)
        vi = model.name_to_variable[name]
        if vi === nothing
            error("Duplicate variable name detected: $(name)")
        end
        return vi
    end
    return nothing
end

function _rebuild_name_to_variable(model::Optimizer)
    model.name_to_variable = Dict{String, Union{Nothing, MOI.VariableIndex}}()
    for (vi, name) in model.variable_names
        if haskey(model.name_to_variable, name)
            model.name_to_variable[name] = nothing
        else
            model.name_to_variable[name] = vi
        end
    end
    return
end

### MOI.ConstraintName

# Each named scalar constraint corresponds to one row of the NLP.
const _NAMED_CONSTRAINT = MOI.ConstraintIndex{<:MOI.AbstractScalarFunction}

function MOI.supports(::Optimizer, ::MOI.ConstraintName, ::Type{MOI.ConstraintIndex{F, S}}) where {F <: MOI.AbstractScalarFunction, S}
    if F == MOI.VariableIndex
        throw(MOI.VariableIndexConstraintNameError())
    end
    return true
end

function MOI.set(
        model::Optimizer,
        attr::MOI.ConstraintName,
        ci::_NAMED_CONSTRAINT,
        name::String,
    )
    MOI.supports(model, attr, typeof(ci))
    MOI.throw_if_not_valid(model, ci)
    if isempty(name)
        delete!(model.constraint_names, ci)
    else
        model.constraint_names[ci] = name
    end
    model.name_to_constraint_index = nothing
    return
end

function MOI.get(model::Optimizer, attr::MOI.ConstraintName, ci::_NAMED_CONSTRAINT)
    MOI.supports(model, attr, typeof(ci))
    MOI.throw_if_not_valid(model, ci)
    return get(model.constraint_names, ci, "")
end

function MOI.get(model::Optimizer, ::Type{MOI.ConstraintIndex}, name::String)
    if model.name_to_constraint_index === nothing
        _rebuild_name_to_constraint_index(model)
    end
    if haskey(model.name_to_constraint_index, name)
        ci = model.name_to_constraint_index[name]
        if ci === nothing
            error("Duplicate constraint name detected: $(name)")
        end
        return ci
    end
    return nothing
end

function _rebuild_name_to_constraint_index(model::Optimizer)
    model.name_to_constraint_index = Dict{String, Union{Nothing, MOI.ConstraintIndex}}()
    for (ci, name) in model.constraint_names
        if haskey(model.name_to_constraint_index, name)
            model.name_to_constraint_index[name] = nothing
        else
            model.name_to_constraint_index[name] = ci
        end
    end
    return
end

### Objective forwarding

function MOI.supports(model::Optimizer, attr::Union{MOI.ObjectiveSense, MOI.ObjectiveFunction})
    return MOI.supports(model.model, attr)
end

MOI.get(model::Optimizer, ::MOI.ObjectiveFunctionType) = model.objective_type

function MOI.set(model::Optimizer, attr::MOI.ObjectiveSense, sense::MOI.OptimizationSense)
    MOI.set(model.model, attr, sense)
    model.solver = nothing
    return
end

function MOI.set(model::Optimizer, attr::MOI.ObjectiveFunction{F}, f::F) where {F <: MOI.AbstractScalarFunction}
    MOI.set(model.model, attr, f)
    model.objective_type = F
    model.solver = nothing
    return
end

# MOI's backend evaluators express every objective as a minimization.
function _objective_sign(model::Optimizer)
    sense = MOI.get(model, MOI.ObjectiveSense())
    return sense == MOI.MAX_SENSE ? -1.0 : sense == MOI.MIN_SENSE ? 1.0 : 0.0
end

### MOI.AutomaticDifferentiationBackend

MOI.supports(::Optimizer, ::MOI.AutomaticDifferentiationBackend) = true

function MOI.get(model::Optimizer, ::MOI.AutomaticDifferentiationBackend)
    return model.ad_backend
end

function MOI.set(
    model::Optimizer,
    ::MOI.AutomaticDifferentiationBackend,
    backend::MOI.Nonlinear.AbstractAutomaticDifferentiation,
)
    new_model = MOI.Nonlinear.model(backend)
    if typeof(new_model) != typeof(model.model)
        if !MOI.is_empty(model)
            error(
                "The automatic-differentiation backend must be set before " *
                    "adding model data.",
            )
        end
        model.model = new_model
    end
    model.solver = nothing
    model.ad_backend = backend
    return
end

### NLPModels wrapper
struct MOIModel{T, E <: MOI.AbstractNLPEvaluator} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    evaluator::E
    jacobian::Vector{Tuple{Int, Int}}
    hessian::Vector{Tuple{Int, Int}}
    counters::NLPModels.Counters
end

NLPModels.obj(nlp::MOIModel, x::AbstractVector{Float64}) = MOI.eval_objective(nlp.evaluator, x)

function NLPModels.grad!(nlp::MOIModel, x::AbstractVector{Float64}, g::AbstractVector{Float64})
    MOI.eval_objective_gradient(nlp.evaluator, g, x)
    return g
end

function NLPModels.cons!(nlp::MOIModel, x::AbstractVector{Float64}, c::AbstractVector{Float64})
    if !isempty(c)
        MOI.eval_constraint(nlp.evaluator, c, x)
    end
    return c
end

function NLPModels.jac_coord!(nlp::MOIModel, x::AbstractVector{Float64}, jac::AbstractVector{Float64})
    if !isempty(jac)
        MOI.eval_constraint_jacobian(nlp.evaluator, jac, x)
    end
    return jac
end

function NLPModels.jprod!(nlp::MOIModel, x::AbstractVector{Float64}, v::AbstractVector{Float64}, Jv::AbstractVector{Float64})
    if !isempty(Jv)
        MOI.eval_constraint_jacobian_product(nlp.evaluator, Jv, x, v)
    end
    return Jv
end

function NLPModels.jtprod!(nlp::MOIModel, x::AbstractVector{Float64}, v::AbstractVector{Float64}, Jtv::AbstractVector{Float64})
    if isempty(v)
        return fill!(Jtv, 0.0)
    elseif !nlp.meta.jprod_available
        # MadNLP also needs this product for fixed-variable duals and quasi-Newton updates.
        rows, cols = NLPModels.jac_structure(nlp)
        return NLPModels.jtprod!(nlp, rows, cols, NLPModels.jac_coord(nlp, x), v, Jtv)
    end
    MOI.eval_constraint_jacobian_transpose_product(nlp.evaluator, Jtv, x, v)
    return Jtv
end

function NLPModels.hess_coord!(nlp::MOIModel, x::AbstractVector{Float64}, l::AbstractVector{Float64}, hess::AbstractVector{Float64}; obj_weight::Float64=1.0)
    MOI.eval_hessian_lagrangian(nlp.evaluator, hess, x, obj_weight, l)
    return hess
end

function NLPModels.hprod!(nlp::MOIModel, x::AbstractVector{Float64}, l::AbstractVector{Float64}, v::AbstractVector{Float64}, Hv::AbstractVector{Float64}; obj_weight::Float64=1.0)
    MOI.eval_hessian_lagrangian_product(nlp.evaluator, Hv, x, v, obj_weight, l)
    return Hv
end

function NLPModels.hess_structure!(nlp::MOIModel, I::AbstractVector{T}, J::AbstractVector{T}) where T
    I .= first.(nlp.hessian)
    J .= last.(nlp.hessian)
    return I, J
end

function NLPModels.jac_structure!(nlp::MOIModel, I::AbstractVector{T}, J::AbstractVector{T}) where T
    I .= first.(nlp.jacobian)
    J .= last.(nlp.jacobian)
    return I, J
end

### MOI.optimize!

function _setup_model(model::Optimizer)
    vars = filter(x -> !_is_parameter(model, x), MOI.get(model.model, MOI.ListOfVariableIndices()))
    model.invalid_model = isempty(vars)
    if model.invalid_model
        return
    end
    evaluator = MOI.Nonlinear.Evaluator(model.model, model.ad_backend, vars)
    bounds = MOIU.constraint_bounds(model.model)
    ncon = length(bounds.lower)
    features = MOI.features_available(evaluator)
    has_hessian = :Hess in features
    has_jacobian_operator = ncon > 0 && :JacVec in features
    has_hessian_operator = :HessVec in features

    # Initialize evaluator using model's structure.
    init_feat = [:Grad]
    if has_hessian
        push!(init_feat, :Hess)
    end
    if has_hessian_operator
        push!(init_feat, :HessVec)
    end
    if ncon > 0
        push!(init_feat, :Jac)
    end
    if has_jacobian_operator
        push!(init_feat, :JacVec)
    end
    MOI.initialize(evaluator, init_feat)
    jacobian = ncon > 0 ? MOI.jacobian_structure(evaluator) : Tuple{Int, Int}[]
    hessian = has_hessian ? MOI.hessian_lagrangian_structure(evaluator) : Tuple{Int, Int}[]
    variable_bounds = MOIU.variable_bounds(model.model)
    islp = model.has_only_linear_constraints && _is_linear(model.objective_type)
    model.nlp = MOIModel(
        NLPModels.NLPModelMeta(
            length(vars),
            lvar = variable_bounds.lower,
            uvar = variable_bounds.upper,
            ncon = ncon,
            lcon = bounds.lower,
            ucon = bounds.upper,
            nnzj = length(jacobian),
            nnzh = length(hessian),
            minimize = true,
            islp = islp,
            name = "MOIModel",
            variable_bounds_analysis=false,
            constraint_bounds_analysis=false,
            jprod_available = has_jacobian_operator,
            hprod_available = has_hessian_operator,
            hess_available = has_hessian,
        ),
        evaluator,
        jacobian,
        hessian,
        NLPModels.Counters(),
    )
    return
end

function MOI.optimize!(model::Optimizer)
    if model.solver === nothing
        _setup_model(model)
    end
    if model.invalid_model
        return
    end

    meta = model.nlp.meta
    for (i, start) in enumerate(model.variable_primal_start)
        meta.x0[i] = isnothing(start) ? clamp(0.0, meta.lvar[i], meta.uvar[i]) : start
    end
    starts = MOI.Nonlinear.constraint_dual_starts(model.model)
    meta.y0 .= .-something.(starts, 0.0)

    options = copy(model.options)
    array_type = pop!(options, :array_type, nothing)
    nlp = isnothing(array_type) ? model.nlp : MadNLP.SparseWrapperModel(array_type, model.nlp)
    if model.silent
        options[:print_level] = MadNLP.ERROR
    end
    # Specific options depending on problem's structure.
    if !meta.hess_available
        options[:hessian_approximation] = MadNLP.CompactLBFGS
    end
    # Set Jacobian to constant if all constraints are linear.
    if model.has_only_linear_constraints
        options[:jacobian_constant] = true
    end
    # Instantiate MadNLP.
    model.solver = MadNLP.MadNLPSolver(nlp; options...)
    result = MadNLP.solve!(model.solver)
    model.result = if isnothing(array_type)
        result
    else
        copy_result_to_cpu(result)
    end
    model.solve_time = model.solver.cnt.total_time
    model.solve_iterations = model.solver.cnt.k
    return
end


function copy_result_to_cpu(stats::MadNLP.MadNLPExecutionStats)
    return MadNLP.MadNLPExecutionStats(
        stats.options,
        stats.status,
        Array(stats.solution),
        stats.objective,
        Array(stats.constraints),
        stats.dual_feas,
        stats.primal_feas,
        Array(stats.multipliers),
        Array(stats.multipliers_L),
        Array(stats.multipliers_U),
        stats.iter,
        stats.counters,
    )
end

const _STATUS_CODES = Dict{MadNLP.Status,MOI.TerminationStatusCode}(
    MadNLP.SOLVE_SUCCEEDED => MOI.LOCALLY_SOLVED,
    MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL => MOI.ALMOST_LOCALLY_SOLVED,
    MadNLP.SEARCH_DIRECTION_BECOMES_TOO_SMALL => MOI.SLOW_PROGRESS,
    MadNLP.DIVERGING_ITERATES => MOI.INFEASIBLE_OR_UNBOUNDED,
    MadNLP.INFEASIBLE_PROBLEM_DETECTED => MOI.LOCALLY_INFEASIBLE,
    MadNLP.UNBOUNDED_PROBLEM_DETECTED => MOI.DUAL_INFEASIBLE,
    MadNLP.MAXIMUM_ITERATIONS_EXCEEDED => MOI.ITERATION_LIMIT,
    MadNLP.MAXIMUM_WALLTIME_EXCEEDED => MOI.TIME_LIMIT,
    MadNLP.INITIAL => MOI.OPTIMIZE_NOT_CALLED,
    MadNLP.RESTORATION_FAILED => MOI.NUMERICAL_ERROR,
    MadNLP.INVALID_NUMBER_DETECTED => MOI.INVALID_MODEL,
    MadNLP.ERROR_IN_STEP_COMPUTATION => MOI.NUMERICAL_ERROR,
    MadNLP.NOT_ENOUGH_DEGREES_OF_FREEDOM => MOI.INVALID_MODEL,
    MadNLP.USER_REQUESTED_STOP => MOI.INTERRUPTED,
    MadNLP.INTERNAL_ERROR => MOI.OTHER_ERROR,
    MadNLP.INVALID_NUMBER_OBJECTIVE => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_GRADIENT => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_CONSTRAINTS => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_JACOBIAN => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_HESSIAN_LAGRANGIAN => MOI.INVALID_MODEL,
)

### MOI.ResultCount

# Ipopt always has an iterate available.
function MOI.get(model::Optimizer, ::MOI.ResultCount)
    return (model.solver !== nothing) ? 1 : 0
end

### MOI.TerminationStatus

function MOI.get(model::Optimizer, ::MOI.TerminationStatus)
    if model.invalid_model
        return MOI.INVALID_MODEL
    elseif model.solver === nothing
        return MOI.OPTIMIZE_NOT_CALLED
    end
    return get(_STATUS_CODES, model.result.status, MOI.OTHER_ERROR)
end

### MOI.RawStatusString

function MOI.get(model::Optimizer, ::MOI.RawStatusString)
    if model.invalid_model
        return "The model has no variable"
    elseif model.solver === nothing
        return "Optimize not called"
    end
    return MadNLP.get_status_output(model.result.status, model.result.options)
end


### MOI.PrimalStatus and MOI.DualStatus

function MOI.get(model::Optimizer, attr::Union{MOI.PrimalStatus, MOI.DualStatus})
    if !(1 <= attr.result_index <= MOI.get(model, MOI.ResultCount()))
        return MOI.NO_SOLUTION
    end
    status = model.result.status
    if status == MadNLP.SOLVE_SUCCEEDED
        return MOI.FEASIBLE_POINT
    elseif status == MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL
        return MOI.NEARLY_FEASIBLE_POINT
    elseif status == MadNLP.INFEASIBLE_PROBLEM_DETECTED
        return MOI.INFEASIBLE_POINT
    else
        return MOI.UNKNOWN_RESULT_STATUS
    end
end

### MOI.SolveTimeSec

MOI.get(model::Optimizer, ::MOI.SolveTimeSec) = model.solve_time

### MOI.BarrierIterations

MOI.get(model::Optimizer,::MOI.BarrierIterations) = model.solve_iterations

### MOI.ObjectiveValue

function MOI.get(model::Optimizer, attr::MOI.ObjectiveValue)
    MOI.check_result_index_bounds(model, attr)
    return _objective_sign(model) * model.result.objective
end

### MOI.VariablePrimal

function MOI.get(
    model::Optimizer,
    attr::MOI.VariablePrimal,
    vi::MOI.VariableIndex,
)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, vi)
    if _is_parameter(model, vi)
        ci = MOI.ConstraintIndex{MOI.VariableIndex, MOI.Parameter{Float64}}(vi.value)
        return MOI.get(model.model, MOI.ConstraintSet(), ci).value
    end
    return model.result.solution[vi.value]
end

### MOI.ConstraintPrimal

function MOI.get(
    model::Optimizer,
        attr::MOI.ConstraintPrimal,
        ci::MOI.ConstraintIndex{MOI.VectorOfVariables, MOI.VectorNonlinearOracle{Float64}},
)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    f = MOI.get(model.model, MOI.ConstraintFunction(), ci)
    return MOI.get.(model, MOI.VariablePrimal(attr.result_index), f.variables)
end

function MOI.get(
    model::Optimizer,
    attr::MOI.ConstraintPrimal,
        ci::MOI.ConstraintIndex{<:MOI.AbstractScalarFunction},
)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    return model.result.constraints[MOIU.rows(model.model, ci)]
end

function MOI.get(
    model::Optimizer,
    attr::MOI.ConstraintPrimal,
        ci::MOI.ConstraintIndex{MOI.VariableIndex},
)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    return MOI.get(model, MOI.VariablePrimal(attr.result_index), MOI.VariableIndex(ci.value))
end

### MOI.ConstraintDual

function MOI.get(
        model::Optimizer,
        attr::MOI.LagrangeMultiplier,
        ci::MOI.ConstraintIndex{MOI.VectorOfVariables, MOI.VectorNonlinearOracle{Float64}},
    )
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    return -model.result.multipliers[MOIU.rows(model.model, ci)]
end

function MOI.get(
        model::Optimizer,
        attr::MOI.ConstraintDual,
        ci::MOI.ConstraintIndex{MOI.VectorOfVariables, MOI.VectorNonlinearOracle{Float64}},
    )
    λ = MOI.get(model, MOI.LagrangeMultiplier(attr.result_index), ci)
    set = MOI.get(model.model, MOI.ConstraintSet(), ci)
    x = MOI.get(model, MOI.ConstraintPrimal(attr.result_index), ci)
    values = zeros(length(set.jacobian_structure))
    set.eval_jacobian(values, x)
    dual = zeros(length(x))
    for ((row, col), value) in zip(set.jacobian_structure, values)
        dual[col] += λ[row] * value
    end
    return dual
end

function MOI.get(
    model::Optimizer,
    attr::MOI.ConstraintDual,
        ci::MOI.ConstraintIndex{<:MOI.AbstractScalarFunction},
)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    return -model.result.multipliers[MOIU.rows(model.model, ci)]
end

function MOI.get(model::Optimizer, attr::MOI.ConstraintDual, ci::MOI.ConstraintIndex{MOI.VariableIndex})
    return MOI.get_fallback(model, attr, ci)
end

function MOI.get(
    model::Optimizer,
    attr::MOI.ConstraintDual,
        ci::MOI.ConstraintIndex{MOI.VariableIndex, MOI.LessThan{Float64}},
)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    return -model.result.multipliers_U[ci.value]
end

function MOI.get(
    model::Optimizer,
    attr::MOI.ConstraintDual,
        ci::MOI.ConstraintIndex{MOI.VariableIndex, MOI.GreaterThan{Float64}},
)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    return model.result.multipliers_L[ci.value]
end

function MOI.get(
    model::Optimizer,
    attr::MOI.ConstraintDual,
        ci::MOI.ConstraintIndex{MOI.VariableIndex, S},
    ) where {S <: Union{MOI.EqualTo{Float64}, MOI.Interval{Float64}}}
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    return model.result.multipliers_L[ci.value] - model.result.multipliers_U[ci.value]
end
