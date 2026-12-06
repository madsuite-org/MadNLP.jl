# Solve small problems on the GPU during precompilation, so the solver's GPU code is
# compiled and cached in this package image. Needs a functional GPU at precompile time.
# GPUs without native Float64 (Arc) run the workload in Float32, the type their models use.
PrecompileTools.@setup_workload begin
    if oneAPI.functional()
        # A failure here (device busy, out of memory, driver problem) must not make the
        # package unloadable: skip the workload and let GPU code compile on first use.
        try
            T = oneAPI.oneL0.module_properties(oneAPI.device()).fp64flags == 0 ? Float32 : Float64
            PrecompileTools.@compile_workload begin
                # Build models in here, not in the setup block: constructing them compiles
                # GPU kernels, and only code compiled inside `@compile_workload` is kept.
                wrapped = MadCore.SparseWrapperModel(oneVector, MadNLPCore.HS15Model(; T))
                MadNLPCore.madnlp(wrapped; print_level = MadNLPCore.ERROR)
                MadNLPCore._precompile_solves(oneVector{T}(undef, 0); sizes = (100, 4096))
            end
        catch err
            @warn "oneMadNLP: the oneAPI precompile workload failed; GPU solves compile on first use" exception = (err, catch_backtrace())
        end
    end
end
