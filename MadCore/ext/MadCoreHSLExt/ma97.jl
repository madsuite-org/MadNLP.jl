@kwdef mutable struct Ma97Options <: AbstractOptions
    ma97_num_threads::Int = 1
    ma97_print_level::Int = -1
    ma97_nemin::Int = 8
    ma97_small::Float64 = 1e-20
    ma97_order::HSLOrdering = METIS
    ma97_scaling::HSLScaling = SCALING_NONE
    ma97_u::Float64 = 1e-8
    ma97_umax::Float64 = 1e-4
    # the pivot order instead of the solver's ordering: row and column i of the factorized
    # matrix are row and column ma97_user_perm[i] (see set_permutation!)
    ma97_user_perm::Union{Nothing, Vector{Int}} = nothing
end

mutable struct Ma97State{T,INT} <: AbstractLinearSolver{T}
    n::INT

    csc::SparseMatrixCSC{T,INT}

    control::Ma97Control{T,INT}
    info::Ma97Info{T,INT}

    akeep::Vector{Ptr{Cvoid}}
    fkeep::Vector{Ptr{Cvoid}}

    opt::Ma97Options
    logger::MadNLPLogger
end

ma97_set_num_threads(n) = HSL.omp_set_num_threads(n)

function Ma97State(
    csc::SparseMatrixCSC{T,INT};
    opt = Ma97Options(),
    logger = MadNLPLogger(),
) where {T,INT}

    ma97_set_num_threads(opt.ma97_num_threads)

    n = INT(csc.n)

    info = Ma97Info{T,INT}()
    control = Ma97Control{T,INT}()
    HSL.ma97_default_control(T, INT, control)

    control.print_level = opt.ma97_print_level
    control.f_arrays = 1
    control.nemin = opt.ma97_nemin
    # ordering 0 reads the pivot order
    control.ordering = opt.ma97_user_perm === nothing ? INT(opt.ma97_order) : INT(0)
    control.small = opt.ma97_small
    control.u = opt.ma97_u
    control.scaling = INT(opt.ma97_scaling)

    akeep = [C_NULL]
    fkeep = [C_NULL]

    HSL.ma97_analyse(
        T,
        INT,
        INT(1),
        n,
        csc.colptr,
        csc.rowval,
        C_NULL,
        akeep,
        control,
        info,
        opt.ma97_user_perm === nothing ? C_NULL : INT.(invperm(opt.ma97_user_perm)),
    )
    info.flag < 0 && throw(SymbolicException())
    M = Ma97State{T,INT}(n, csc, control, info, akeep, fkeep, opt, logger)
    finalizer(finalize, M)
    return M
end
function factorize!(M::Ma97State{T,INT}) where {T,INT}
    HSL.ma97_factor(
        T,
        INT,
        INT(4),
        C_NULL,
        C_NULL,
        M.csc.nzval,
        M.akeep,
        M.fkeep,
        M.control,
        M.info,
        C_NULL,
    )
    M.info.flag < 0 && throw(FactorizationException())
    return M
end
function solve_linear_system!(M::Ma97State{T,INT}, rhs::Vector{T}) where {T,INT}
    HSL.ma97_solve(T, INT, INT(0), INT(1), rhs, M.n, M.akeep, M.fkeep, M.control, M.info)
    M.info.flag < 0 && throw(SolveException())
    return rhs
end
is_inertia(::Ma97State) = true
function inertia(M::Ma97State)
    return (M.info.matrix_rank - M.info.num_neg, M.n - M.info.matrix_rank, M.info.num_neg)
end

function finalize(M::Ma97State{T,INT}) where {T,INT}
    HSL.ma97_finalise(T, INT, M.akeep, M.fkeep)
end

function improve!(M::Ma97State)
    if M.control.u == M.opt.ma97_umax
        @debug(M.logger, "improve quality failed.")
        return false
    end
    M.control.u = min(M.opt.ma97_umax, M.control.u^0.75)
    @debug(M.logger, "improved quality: pivtol = $(M.control.u)")
    return true
end
reset!(M::Ma97State; reanalyze::Bool = false) = (M.control.u = M.opt.ma97_u; M)
introduce(::Ma97State) = "ma97 v$(HSL.HSL_MA97_version())"
input_type(::Type{Ma97State}) = :csc
default_options(::Type{Ma97State}) = Ma97Options()
is_supported(::Type{Ma97State}, ::Type{T}) where T <: AbstractFloat = HSL.is_supported(Val(:hsl_ma97), T)
