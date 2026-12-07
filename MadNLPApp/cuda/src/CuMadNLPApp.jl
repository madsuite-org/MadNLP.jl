"""
    CuMadNLPApp

libcumadnlp: MadNLP on a CUDA GPU (cuMadNLP, cuDSS) as a cnlp solver library, separate from
the CPU library libmadnlp. Its entry point is `cnlp_solve_device`; `cnlp_solve` (a host
problem) is refused and points to libmadnlp. The device path is MadNLPApp's own
(`MadNLPApp/src/solver.jl`, `device.jl`, included here), without the CPU solvers (MUMPS,
HSL, Krylov) and the AMPL interface.
"""
module CuMadNLPApp

import MadCore, MadNLPCore, NLPModels, CNLPLib, CUDACore, cuMadNLP
using NLPModels: AbstractNLPModel
using CNLPLib: CNLPDeviceProblem, CNLPProblem, CNLPResult, ProblemModel
using PrecompileTools: @setup_workload, @compile_workload
const GPUCompiler = CUDACore.GPUCompiler

# no HSL in this library: the options pass through unchanged
hsl_options!(kw::Vector{Pair{Symbol, Any}}) = kw

const APP = joinpath(@__DIR__, "..", "..")
include(joinpath(APP, "src", "solver.jl"))
include(joinpath(APP, "src", "device.jl"))
include(joinpath(APP, "build", "MadNLPAppCUDAWarmup", "src", "multiarch.jl"))

const VERSION_STRING = "0.1.0"

"The cnlp solver interface's device entry point (`cnlp_solver.h` 0.2): CUDA."
Base.@ccallable function cnlp_solve_device(
        p::Ptr{CNLPProblem}, d::Ptr{CNLPDeviceProblem}, nopt::Int64,
        keys::Ptr{Ptr{UInt8}}, vals::Ptr{Ptr{UInt8}}, result::Ptr{CNLPResult}
    )::Int64
    dev = unsafe_load(d).device
    if dev != CNLPLib.CNLP_DEVICE_CUDA
        CNLPLib.set_failure!(result, "cumadnlp: device $dev is not supported (CUDA is $(CNLPLib.CNLP_DEVICE_CUDA))")
        return Int64(1)
    end
    if !CUDACore.functional()
        CNLPLib.set_failure!(result, "cumadnlp: no usable CUDA GPU")
        return Int64(2)
    end
    if isempty(CUDACore.CUDA_Runtime.libcublas)
        CNLPLib.set_failure!(result, "cumadnlp: its CUDA libraries are not installed")
        return Int64(2)
    end
    return c_solve_device(p, d, nopt, keys, vals, result)
end

"A host problem: this library solves on the GPU only."
Base.@ccallable function cnlp_solve(
        problem::Ptr{CNLPProblem}, nopt::Int64, keys::Ptr{Ptr{UInt8}},
        vals::Ptr{Ptr{UInt8}}, result::Ptr{CNLPResult}
    )::Int64
    CNLPLib.set_failure!(result, "cumadnlp solves on a CUDA GPU (--device cuda); for the CPU use libmadnlp")
    return Int64(1)
end

Base.@ccallable cnlp_solver_version()::Int64 = Int64(CNLPLib.CNLP_SOLVER_VERSION)
Base.@ccallable cnlp_solver_name(buf::Ptr{UInt8}, cap::Int64)::Int64 = CNLPLib.copyout("cumadnlp", buf, cap)
Base.@ccallable cumadnlp_version(buf::Ptr{UInt8}, cap::Int64)::Int64 = CNLPLib.copyout(VERSION_STRING, buf, cap)

# The GPU kernels the image carries, and putting them back where the lookup finds them.
#
# GPUCompiler caches a compiled kernel as a CodeInstance of the kernel's MethodInstance, owned by
# GPUCompiler, in the MethodInstance's cache. From Julia 1.14, writing an image with native code
# rebuilds every MethodInstance's cache to hold only the CodeInstances Julia's own code generator
# produced (`jl_rewrite_mi_caches`, src/staticdata.c), so the kernels' CodeInstances are left out
# of the caches, and every kernel would be compiled again at run time. The image build records them
# (`keep_kernels!`, called by build/libcumadnlp.jl), which keeps them in the image; `__init__`
# inserts them into their caches again (`relink_kernels!`). On Julia 1.12 they are still in place,
# and nothing is inserted.
const KEPT_KERNELS = Ref{Vector{Tuple{Core.MethodInstance, Core.CodeInstance}}}(Tuple{Core.MethodInstance, Core.CodeInstance}[])
const RELINKED = Ref(0)

"Record the compiled GPU kernels for the image (at build time, by the image file)."
function keep_kernels!()
    KEPT_KERNELS[] = [(k[1], k[3]) for k in compiled_kernels()]
    return length(KEPT_KERNELS[])
end

function on_chain(mi::Core.MethodInstance, ci::Core.CodeInstance)
    c = isdefined(mi, :cache) ? mi.cache : nothing
    while c !== nothing
        c === ci && return true
        c = isdefined(c, :next) ? c.next : nothing
    end
    return false
end

"Insert the recorded kernels that are not in their MethodInstance's cache; returns how many."
function relink_kernels!()
    n = 0
    for (mi, ci) in KEPT_KERNELS[]
        on_chain(mi, ci) && continue
        ccall(:jl_mi_cache_insert, Cvoid, (Any, Any), mi, ci)
        n += 1
    end
    return n
end

"""
    cumadnlp_debug() -> Int64

Diagnostic: the GPU kernels the image carries (CUDA results in GPUCompiler-owned code
instances), how many are valid at the current world, and the world ranges of a few.
"""
Base.@ccallable function cumadnlp_debug()::Int64
    ks = compiled_kernels()
    w = Base.get_world_counter()
    valid = count(k -> k[3].min_world <= w <= k[3].max_world, ks)
    println(Core.stdout, "cumadnlp_debug: kernels with images ", length(ks), "; valid at world ", w, ": ", valid)
    for k in ks[1:min(5, end)]
        ci = k[3]
        println(Core.stdout, "  ", ci.def.def.name, " worlds ", ci.min_world, ":", ci.max_world, " owner ", typeof(ci.owner))
    end
    println(Core.stdout, "recorded at build: ", length(KEPT_KERNELS[]), "; relinked at load: ", RELINKED[])
    flush(Core.stdout)
    return Int64(length(ks))
end

function __init__()
    RELINKED[] = relink_kernels!()   # first: before anything looks a kernel up
    append!(empty!(BLAS), CNLPLib.blas_state())
    # When the library loads (not while it is being built), bring up the GPU and solve a tiny
    # problem on it: the CUDA context, the cuBLAS, cuSPARSE and cuDSS handles, the solver's
    # kernels and cuDSS's first call are then done before a caller's solve, which keeps only
    # the work that depends on its model. MADNLPAPP_WARMUP=0 skips it. (As MadNLPApp did at
    # 148bda6b, before the CPU and GPU libraries were one.)
    # MADNLPAPP_WARMUP: 1 (default) the toy without and with a fixed variable, 2 without only,
    # 3 with only, 0 none. With MADNLPAPP_TRACE=1 the warm-up reports its time.
    mode = get(ENV, "MADNLPAPP_WARMUP", "1")
    if ccall(:jl_generating_output, Cint, ()) == 0 && mode != "0"
        TRACE.on = 0   # quietly: MADNLPAPP_TRACE reports describe the caller's solves
        t = time()
        try
            if CUDACore.functional()
                mode in ("1", "2") && solve_toy_device(false)
                mode in ("1", "3") && solve_toy_device(true)
            end
        catch err
            @warn "cumadnlp: the GPU warm-up failed; the first solve brings up the GPU instead" exception = err
        end
        get(ENV, "MADNLPAPP_TRACE", "0") == "1" &&
            println(stderr, string("madnlp: GPU warm-up at load (mode ", mode, ") ", round(Int, 1000 * (time() - t)), " ms"))
    end
    TRACE.on = -1   # read MADNLPAPP_TRACE at the first solve (an image keeps the build's setting)
    return nothing
end

# The device warm-up (as MadNLPAppCUDAWarmup does for libmadnlp): cuMadNLP's GPU precompile
# routine, the device entry point with and without a fixed variable, and the kernels compiled
# for other GPU architectures. Skipped without a GPU (the library then compiles at run time).
@setup_workload begin
    @compile_workload begin
        if CUDACore.functional()
            Base.get_extension(CNLPLib, :CNLPLibCUDAExt) === nothing && error("CNLPLib's CUDA extension is not loaded")
            like = CUDACore.CuVector{Float64}(undef, 0)
            MadNLPCore._precompile_solves(like)   # (no dense LAPACK: cuSOLVER is not in the bundle)
            # a large problem under each preset: the prefix sums and sorts of long arrays take a
            # multi-tile path (AcceleratedKernels: scan_tile, tile_aggregates, merge_pass) that the
            # small problems above never reach, and a large model would compile them at run time
            MadNLPCore._precompile_solves(
                like; sizes = (200_000,),
                presets = (MadNLPCore.ShiftedPreset, MadNLPCore.AugmentedPreset, MadNLPCore.CondensedPreset)
            )
            # prefix sums of long index arrays (a large model's structure: cumsum and accumulate(+),
            # the multi-tile kernels), for both index types
            for T in (Int32, Int64)
                v = CUDACore.CuVector{T}(undef, 2_000_000); fill!(v, one(T))
                w = similar(v)
                # each form compiles its own kernels: a new array or a separate destination loads
                # through AcceleratedKernels' ScanLoad, a scan in place through `identity` (what a
                # large model's structure takes: cumsum!(v, v), accumulate!(+, v, v))
                cumsum(v); accumulate(+, v); cumsum!(w, v); accumulate!(+, w, v)
                cumsum!(v, v); fill!(v, one(T)); accumulate!(+, v, v)
            end
            CUDACore.synchronize()
            solve_toy_device(false)
            solve_toy_device(true)
            compile_for(VersionNumber.(split(get(ENV, "MADNLPAPP_CUDA_CAPS", "7.0,7.5,8.0,8.6,8.9,9.0"), ',')))
        end
    end
end

end # module
