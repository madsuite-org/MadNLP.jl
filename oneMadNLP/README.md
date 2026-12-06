# oneMadNLP

The Intel GPU entry point of MadNLP: it loads [MadNLPCore](../MadNLPCore) with the GPU KKT systems of [MadCore](../MadCore) and SparseDirectSolver.jl as the default sparse linear solver. Requires Julia 1.13.

Load [MadNLP](../MadNLP) as well to solve models on the CPU or to use JuMP.

oneMadNLP is one of the packages of the [MadNLP.jl](https://github.com/madsuite-org/MadNLP.jl) repository; see the [package table](https://github.com/madsuite-org/MadNLP.jl#installation) there for how they fit together.

Documentation: [GPU acceleration](https://madsuite.org/MadNLP.jl/dev/tutorials/gpu/), [Installation](https://madsuite.org/MadNLP.jl/dev/installation/).
