using MadNLP, MINLPTests, Test

const OPTIMIZER = ()->MadNLP.Optimizer(
    kkt_system=MadNLP.DenseKKTSystem,
    linear_solver=MadNLP.LapackCPUSolver,
    print_level=MadNLP.ERROR
)

@testset "MINLPTests" begin
    ###
    ### nlp-expr tests.
    ###

    MINLPTests.test_nlp_expr(
        OPTIMIZER,
        exclude = [
            "005_011",  # Uses the function `\`
            "006_010",  # User-defined function without Hessian (autodiff only provides 1st order)
            "009_010",  # Objective is non-smooth
        ],
        objective_tol = 1e-5,
        primal_tol = 1e-5,
        dual_tol = NaN,
    )

    ###
    ### nlp-cvx-expr tests.
    ###

    MINLPTests.test_nlp_cvx_expr(
        OPTIMIZER,
    )
end

