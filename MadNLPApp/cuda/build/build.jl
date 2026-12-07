# Build libcumadnlp (MadNLP on a CUDA GPU, CuMadNLPApp) into its own bundle:
#
#   julia --project=MadNLPApp/cuda/build MadNLPApp/cuda/build/build.jl OUT
#
#   OUT/cumadnlp/lib/libcumadnlp.so        cnlp_solve_device (+ a private Julia runtime)
#   OUT/cumadnlp/lib/libcnlp_cumadnlp.so   the same, under the name `cnlp` looks for
#   OUT/artifacts/cuda-HASH                the CUDA libraries, a separate download
#
# Needs a CUDA GPU: the device warm-up solves on it. The steps are MadNLPApp/build/build.jl's.
using JuliaC, Random, SHA

function build_library(
        name::AbstractString, image::AbstractString, project::AbstractString,
        out::AbstractString; trim::AbstractString = "no"
    )
    dest = joinpath(abspath(out), name)
    rm(dest; recursive = true, force = true); mkpath(dest)
    # the CPUs the binary runs on: any x86-64, with code cloned for the common extensions
    cpu = get(ENV, "JULIA_CPU_TARGET", "generic;sandybridge,-xsaveopt,clone_all;haswell,-rdrnd,base(1);x86-64-v4,-rdrnd,base(1)")
    img = JuliaC.ImageRecipe(
        file = image, project = project, cpu_target = cpu, output_type = "--output-lib", add_ccallables = true,
        trim_mode = trim, julia_args = ["--experimental"], verbose = true
    )
    t = @elapsed JuliaC.compile_products(img)
    link = JuliaC.LinkRecipe(image_recipe = img, outname = joinpath(dest, "lib" * name), rpath = JuliaC.RPATH_BUNDLE)
    JuliaC.link_products(link)
    # a salt of its own for the privatized runtime (identical salts collide)
    fetch(
        Threads.@spawn begin
            Random.seed!(rand(Random.RandomDevice(), UInt128))
            JuliaC.bundle_products(JuliaC.BundleRecipe(link_recipe = link, output_dir = dest, privatize = true))
        end
    )
    # share/julia/artifacts stays: the libraries the image's packages load (MUMPS, OpenBLAS32,
    # METIS, the CUDA libraries, ...), so that the bundle needs nothing from a Julia installation
    symlink("lib" * name * ".so", joinpath(dest, "lib", "libcnlp_" * name * ".so"))
    return dest, t
end

app = dirname(@__DIR__)
trim = length(ARGS) >= 2 ? ARGS[2] : "no"
# the build environment: MadNLPApp and MadNLPAppCUDAWarmup, whose workload compiles the device path
dest, t = build_library("cumadnlp", joinpath(@__DIR__, "libcumadnlp.jl"), @__DIR__, ARGS[1]; trim)

# The CUDA libraries a GPU solve loads (cuBLAS, cuSPARSE, cuSOLVER, cuDSS, ...: about 2 GB)
# are a separate download: moved out of the bundle into one artifact, OUT/artifacts/cuda-HASH
# (runtime/ and cudss/), listed in the bundle's ARTIFACTS file for the cuda device, so `cnlp
# install` fetches it only for a GPU and every library naming the same artifact shares one
# copy (see cnlplib's docs/src/models.md). It is privatized as one unit, so it holds all the
# libraries those load: its own copies of nvJitLink and nvRTC as well, which the bundle also
# keeps (CUDA_Compiler_jll loads them when the library starts). The CUDA runtime library
# itself stays (CUDACore's initialization needs it), and so do the artifact folders, empty:
# the JLLs then load nothing and a GPU solve is refused (deps/, "MadNLPApp:").
function content_hash(dir)
    ctx = SHA.SHA256_CTX()
    for (root, _, files) in walkdir(dir), f in sort(files)
        p = joinpath(root, f)
        SHA.update!(ctx, codeunits(relpath(p, dir)))
        SHA.update!(ctx, islink(p) ? codeunits(readlink(p)) : SHA.sha256(read(p)))
    end
    return bytes2hex(SHA.digest!(ctx))[1:40]
end
arts = joinpath(dest, "share", "julia", "artifacts")
with(f) = only(filter(d -> isfile(joinpath(arts, d, "lib", f)), readdir(arts)))
runtime, compiler, cudss = with("libcublas.so"), with("libnvJitLink.so"), with("libcudss.so")
outart = joinpath(abspath(ARGS[1]), "artifacts"); mkpath(outart)
stage = mktempdir(outart)
mkpath(joinpath(stage, "runtime")); mkpath(joinpath(stage, "cudss"))
# CUDA libraries no GPU solve loads: the FFT, random numbers, the dense LAPACK (cuSOLVER: only
# the dense KKT systems, which libcumadnlp leaves out), profiling. Removed, not moved.
const UNUSED = ("libcufft", "libcufftw", "libcurand", "libcusolver", "libcusolverMg", "libcupti", "libnvperf_host", "libnvperf_target")
unused(f) = any(u -> startswith(f, u * ".so"), UNUSED)
for f in readdir(joinpath(arts, runtime, "lib"))
    startswith(f, "libcudart") && continue
    unused(f) ? rm(joinpath(arts, runtime, "lib", f)) : mv(joinpath(arts, runtime, "lib", f), joinpath(stage, "runtime", f))
end
for f in readdir(joinpath(arts, compiler, "lib"))
    startswith(f, "libnvJitLink") || startswith(f, "libnvrtc") || continue
    cp(joinpath(arts, compiler, "lib", f), joinpath(stage, "runtime", f); follow_symlinks = false)
end
for f in readdir(joinpath(arts, cudss))
    mv(joinpath(arts, cudss, f), joinpath(stage, "cudss", f))
end
# cuDSS loads cuBLAS and nvRTC by name, looked up beside it ($ORIGIN): links to runtime/
for f in readdir(joinpath(stage, "runtime"))
    l = joinpath(stage, "cudss", "lib", f)
    ispath(l) || islink(l) || symlink(joinpath("..", "..", "runtime", f), l)
end
a = string("cuda-", content_hash(stage))
rm(joinpath(outart, a); recursive = true, force = true); mv(stage, joinpath(outart, a))
lines = [
    string(a, "/runtime share/julia/artifacts/", runtime, "/lib cuda"),
    string(a, "/cudss share/julia/artifacts/", cudss, " cuda"),
]
open(io -> foreach(l -> println(io, l), lines), joinpath(dest, "ARTIFACTS"), "a")
println("the CUDA libraries, a separate download: ", join(lines, "; "))
# What else the bundle carries and a GPU solve does not use (each JLL loads a library only when
# its file is there: deps/, "MadNLPApp: a library left out"):
#   - CUDA_Driver_jll's forward-compatible driver: the system's NVIDIA driver is used instead
#   - pocl (KernelAbstractions' OpenCL CPU backend)
#   - CUDA_Compiler_jll's compiler but ptxas (CUDACore asks ptxas for its version when it makes
#     a context), libdevice and the device runtime (a kernel the image lacks is compiled at run time)
#   - the image's debug information and static symbol table (the dynamic symbols stay)
function clear(dir; keep = String[])
    for (root, _, files) in walkdir(dir), f in files
        p = joinpath(root, f)
        relpath(p, dir) in keep || rm(p)
    end
    return
end
clear(joinpath(arts, with("libcuda.so")))
clear(joinpath(arts, with("libpocl_standalone.so")))
# kept: ptxas, and what compiling a kernel at run time needs (libdevice, the device runtime), so
# that a kernel the image does not carry is still compiled on first use
clear(joinpath(arts, compiler); keep = ["bin/ptxas", "nvvm/libdevice/libdevice.10.bc", "lib/libcudadevrt.a"])
let lib = joinpath(dest, "lib", "libcumadnlp.so")
    # debug info and the static symbol table
    run(`strip --strip-unneeded -o $lib.tmp $lib`); mv("$lib.tmp", lib; force = true)
end
println("built $(dest) in $(round(t; digits = 1)) s (trim = $trim)")
