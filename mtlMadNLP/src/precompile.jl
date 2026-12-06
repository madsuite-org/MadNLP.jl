# Solve small problems on the GPU during precompilation, so the solver's GPU code is
# compiled and cached in this package image. Needs a functional GPU at precompile time.
# Metal has no Float64, so the workload runs in Float32.
PrecompileTools.@setup_workload begin
    if Metal.functional()
        # A failure here (device busy, out of memory, driver problem) must not make the
        # package unloadable: skip the workload and let GPU code compile on first use.
        try
            PrecompileTools.@compile_workload begin
                # Build models in here, not in the setup block: constructing them compiles
                # GPU kernels, and only code compiled inside `@compile_workload` is kept.
                wrapped = MadCore.SparseWrapperModel(MtlVector, MadNLPCore.HS15Model(; T = Float32))
                MadNLPCore.madnlp(wrapped; print_level = MadNLPCore.ERROR)
                MadNLPCore._precompile_solves(MtlVector{Float32}(undef, 0); sizes = (100, 4096))
            end
        catch err
            @warn "mtlMadNLP: the Metal precompile workload failed; GPU solves compile on first use" exception = (err, catch_backtrace())
        end
    end
end
