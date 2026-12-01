```@meta
CurrentModule = MadNLP
```

# MadNLP solver

MadNLP takes as input a nonlinear program encoded as
a `AbstractNLPModel` and solves it using an interior-point method.
The main entry point is the function `madnlp`:
```@docs
madnlp
madsuite
MadNLPExecutionStats
```

In detail, the function [`madnlp`](@ref) builds a `MadNLPSolver` storing all
the required structures in the solution algorithm. Once the
`MadNLPSolver` instantiated, the function `solve!` is applied to solve the
nonlinear program with MadNLP's interior-point algorithm.

```@docs
MadNLPSolver
solve!

```

Users can also define a termination criteria by using the `intermediate_callback` solver option.
Besides termination, this is also useful for accessing the internal state of the solver and custom logging.
The callback is called as `callback(solver, mode)` at each iteration (`mode` tells whether the
solver is in its regular, restoration or robust phase), and the solver stops with
`USER_REQUESTED_STOP` when it returns `false`. Any function with this signature can be passed:
```julia
madnlp(nlp; intermediate_callback = (solver, mode) -> solver.cnt.k < 10)
```

A solver can be reused for a sequence of instances with the same structure (see
[Reusing a solver](../tutorials/warmstart.md#Reusing-a-solver)):
```@docs
reset!(::MadNLPSolver)
```
