# mtlMadNLP

The Apple GPU entry point of MadNLP: it loads [MadNLPCore](../MadNLPCore) with the GPU KKT systems of [MadCore](../MadCore) and SparseDirectSolver.jl as the linear solver. Metal has no `Float64`, so models use `Float32`. Requires Julia 1.13.

Load [MadNLP](../MadNLP) as well to solve models on the CPU or to use JuMP.

mtlMadNLP is one of the packages of the [MadNLP.jl](https://github.com/madsuite-org/MadNLP.jl) repository; see the [package table](https://github.com/madsuite-org/MadNLP.jl#installation) there for how they fit together.

Documentation: [Apple silicon](https://madsuite.org/MadNLP.jl/dev/tutorials/apple/), [Installation](https://madsuite.org/MadNLP.jl/dev/installation/).
