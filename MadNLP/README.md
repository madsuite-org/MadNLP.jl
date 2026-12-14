# MadNLP

A nonlinear programming solver based on the filter line-search interior-point method. This is the CPU entry point: it loads [MadNLPCore](../MadNLPCore) with MUMPS as the default linear solver, and provides the MathOptInterface wrapper for JuMP.

MadNLP is one of the packages of the [MadNLP.jl](https://github.com/madsuite-org/MadNLP.jl) repository; see the [package table](https://github.com/madsuite-org/MadNLP.jl#installation) there for how they fit together.

Documentation: [Documentation](https://madsuite.org/MadNLP.jl/dev/), [Quickstart](https://madsuite.org/MadNLP.jl/dev/quickstart/).
