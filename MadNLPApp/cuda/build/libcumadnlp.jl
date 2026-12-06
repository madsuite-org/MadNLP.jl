# The image of libcumadnlp: CuMadNLPApp, whose precompile workload compiled the device path.
using BundleDepot   # first: its __init__ narrows the depot path before any other package's runs
using CUDACore, cuMadNLP, CuMadNLPApp
const GPUCompiler = first(m for m in Base.loaded_modules_array() if nameof(m) == :GPUCompiler)
const GPUToolbox = first(m for m in Base.loaded_modules_array() if nameof(m) == :GPUToolbox)
# as in MadNLPApp/build/libmadnlp.jl: kernel-key comparisons, the trace hook, the worker wait
for m in Base.loaded_modules_array(), n in names(m; all = true)
    startswith(string(n), "gpu_") && isdefined(m, n) || continue
    f = getfield(m, n)
    f isa Function || continue
    K = Tuple{UInt64, UInt64, typeof(f)}
    precompile(isequal, (K, K))
end
precompile(CuMadNLPApp.kernel_hook, (GPUCompiler.CompilerJob{GPUCompiler.PTXCompilerTarget, CUDACore.CUDACompilerParams},))
precompile(Tuple{typeof(GPUToolbox.perform!), GPUToolbox.WaitRequest{typeof(CUDACore.worker_synchronize), Tuple{CUDACore.CuStream, CUDACore.CuContext}, CUDACore.cudaError_enum}})
for n in 4:16
    precompile(Tuple{typeof(Base.getindex), Type{Symbol}, ntuple(_ -> Symbol, n)...})
end
precompile(Tuple{typeof(Base.getindex), Type{Symbol}, Symbol, Symbol, Symbol, Vararg{Symbol}})
for io in (Base.PipeEndpoint, Base.TTY, IOStream), f in (println, print)
    precompile(f, (io, String))
    precompile(flush, (io,))
end
# the method instances traced runs still compiled at run time (precompile_statements.jl)
module PrecompileStatements end
let file = joinpath(@__DIR__, "precompile_statements.jl")
    isfile(file) && CuMadNLPApp.CNLPLib.eval_statements(PrecompileStatements, file)
end
# the compiled GPU kernels, recorded so that the image carries them (CuMadNLPApp.keep_kernels!)
CuMadNLPApp.keep_kernels!()
