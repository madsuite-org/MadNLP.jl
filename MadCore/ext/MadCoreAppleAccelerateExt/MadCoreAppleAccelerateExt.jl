module MadCoreAppleAccelerateExt

# The sparse solvers of Accelerate exist on macOS only. AppleAccelerate also forwards BLAS and
# LAPACK to Accelerate (macOS 13.4+), so LapackCPUSolver runs on Accelerate too.
@static if Sys.isapple()
    include("accelerate.jl")
end

end # module
