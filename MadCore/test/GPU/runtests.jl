using Test, MadNLP, MadCore, MadNLPTests
import SparseArrays
import SparseDirectSolver  # loads MadCoreSDSExt (SDSSolver)
import AMD, Metis  # load MadCoreAMDExt and MadCoreMetisExt (the orderings of kkt_ordering)

# The GPU entry points set the option presets for GPU models; CI installs the one
# matching the runner's GPU.
const HAS_CUDA = try
    using CUDA, CUDSS, CuMadNLP
    true
catch
    false
end

const HAS_AMDGPU = try
    using AMDGPU, RocMadNLP
    true
catch
    false
end

# CI runs the Metal tests in job test-metal, on a self-hosted Apple-silicon runner; elsewhere
# they run where Metal and MtlMadNLP (Julia 1.13) are installed. With MADNLP_REQUIRE_METAL=1
# (set by that job) a failure to load them, or a Metal that is not functional, is an error
# rather than a reason to skip the Metal tests.
const REQUIRE_METAL = get(ENV, "MADNLP_REQUIRE_METAL", "0") == "1"
const HAS_METAL = try
    using Metal, MtlMadNLP
    true
catch
    REQUIRE_METAL && rethrow()
    false
end
REQUIRE_METAL && !Metal.functional() && error("MADNLP_REQUIRE_METAL=1, but Metal.jl is not functional")

@testset "MadCore GPU test" begin
    include("cpu_test.jl")
    include("gpu_test.jl")
    include("timer_test.jl")
    include("spmv_test.jl")
    include("augmented_transfer_test.jl")
    include("coo_to_csc_test.jl")
    if HAS_CUDA && CUDA.functional()
        test_augmented_transfer(CuArray, MadCore.LapackCUDASolver)
        test_coo_to_csc(CuArray)
        include("densekkt_cuda.jl")
        include("lapack_cuda.jl")
        include("condensed_mul_cuda.jl")
        # Need to add support for CompactLBFGS in SparseCondensedKKTSystem (Issue #563)
        # include("sparsekkt_cuda.jl")
        include("schur_cuda_test.jl")
        include("zero_compile_cuda.jl")
    end
    if HAS_AMDGPU && AMDGPU.functional()
        test_augmented_transfer(ROCArray, MadCore.LapackROCmSolver)
        test_coo_to_csc(ROCArray)
        include("densekkt_rocm.jl")
        # Need to add support for CompactLBFGS in SparseCondensedKKTSystem (Issue #563)
        # include("sparsekkt_rocm.jl")
    end
    if HAS_METAL && Metal.functional()
        test_coo_to_csc(MtlArray)
        include("densekkt_metal.jl")
    end
end
