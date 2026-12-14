using Pkg

ROOT = pwd()

# A runner's registry may predate a release that a compat entry already requires.
Pkg.Registry.update()

# Develop the packages of this repository first, so that the documentation is built from
# this checkout and not from the registered releases.
Pkg.develop(
    [
        PackageSpec(path = joinpath(ROOT, "MadCore")),
        PackageSpec(path = joinpath(ROOT, "MadNLPCore")),
        PackageSpec(path = joinpath(ROOT, "MadNLP")),
        PackageSpec(path = joinpath(ROOT, "CuMadNLP")),
        PackageSpec(path = joinpath(ROOT, "MadNLPTests")),
    ]
)
Pkg.update()
Base.compilecache(Base.identify_package("MadNLPTests"))
Base.compilecache(Base.identify_package("CuMadNLP"))
Base.compilecache(Base.identify_package("MadNLP"))
Pkg.instantiate()
