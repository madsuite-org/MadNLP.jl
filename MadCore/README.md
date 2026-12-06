# MadCore

The common layer of the MadSuite interior-point solvers, such as [MadNLP](../MadNLP) (nonlinear programming), [MadIPM](https://github.com/madsuite-org/MadIPM.jl) (linear programming) and [CCOpt](https://github.com/madsuite-org/CCOpt.jl) (mathematical programs with complementarity constraints): callbacks, KKT systems, the linear solver interface and options. The GPU backends (CUDA, AMDGPU, oneAPI, Metal) and the external linear solvers (HSL, Pardiso, MUMPS, Krylov.jl, SparseDirectSolver.jl, …) are package extensions.

Users normally load one of these solvers rather than MadCore directly.

MadCore is one of the packages of the [MadNLP.jl](https://github.com/madsuite-org/MadNLP.jl) repository; see the [package table](https://github.com/madsuite-org/MadNLP.jl#installation) there for how they fit together.

Documentation: [MadCore public API](https://madsuite.org/MadNLP.jl/dev/lib/madcore/).
