# Options

parse_option(::Type{Module},str::String) = eval(Symbol(str))
parse_option(::Type{<:AbstractUserCallback}, f::AbstractUserCallback) = f
parse_option(::Type{<:AbstractUserCallback}, f::Any) = FunctionUserCallback(f)
parse_option(type::Type{T},i::Int64) where {T<:Enum} = type(i)
# A real option takes the type of its field, e.g. `bound_relax_factor = 0.0` for a solver in
# `Float32` or in `ForwardDiff.Dual`.
parse_option(::Type{T}, x::Real) where {T<:Real} = convert(T, x)

# The value `val` of the option `key` of the options type `O`, as the type of its field. A value
# that cannot be taken as one is refused with the name of the option, not with the bare
# `MethodError` of `parse_option` or of a conversion.
function parse_option_value(::Type{O}, key::Symbol, val) where {O}
    T = fieldtype(O, key)
    val isa T && return val
    return try
        parse_option(T, val)
    catch err
        err isa Union{MethodError, InexactError, ArgumentError} || rethrow()
        throw(
            ArgumentError(
                "option `$key` takes a value of type $T; got $(repr(val)) of type $(typeof(val))",
            )
        )
    end
end

function set_options!(opt::AbstractOptions, options)
    other_options = Dict{Symbol, Any}()
    for (key, val) in options
        if hasproperty(opt, key)
            setproperty!(opt, key, parse_option_value(typeof(opt), key, val))
        else
            other_options[key] = val
        end
    end
    return other_options
end

is_dense_callback(nlp) = !nlp.meta.sparse_jacobian && !nlp.meta.sparse_hessian

"""
    default_sparse_solver(nlp)

Return the sparse linear solver used when the option `linear_solver` is not set.
MadCore and MadNLPCore return [`DummySolver`](@ref), which throws an error when the
solver is built; MadNLP sets the default to [`MumpsSolver`](@ref).
"""
default_sparse_solver(nlp) = DummySolver

"""
    default_dense_solver(nlp)

Return the dense linear solver used when the option `linear_solver` is not set and the
model has dense callbacks or the KKT system is dense. The default is `LapackCPUSolver`;
the GPU entry points set it for their array types.
"""
default_dense_solver(nlp) = LapackCPUSolver

# A `Base` warning rather than the solver's logger: an option name with a typo is silenced
# along with the iteration log under `print_level = ERROR` or JuMP's `set_silent`.
function print_ignored_options(logger,option_dict)
    names = sort!([string(key) for key in keys(option_dict)])
    Base.@warn("The following options are ignored: " * join(names, ", "))
    return
end

function get_primary_options(options, keys = (:tol, :linear_solver, :callback, :kkt_system))
    primary_opt = Dict{Symbol,Any}()
    remaining_opt = Dict{Symbol,Any}()
    for (k,v) in options
        if k in keys
            primary_opt[k] = v
        else
            remaining_opt[k] = v
        end
    end

    return primary_opt, remaining_opt
end

"""
    default_options(
        nlp::AbstractNLPModel,
        kkt::Type,
        linear_solver::Type,
    )

Return the default options for `linear_solver` associated to the KKT system `kkt` and `nlp`.
"""
default_options(nlp::AbstractNLPModel, kkt, linear_solver) = default_options(linear_solver)
