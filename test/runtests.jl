module GridapROMsTests

using Test

@testset "utils" begin include("FEM/utils.jl") end
@testset "param data structures" begin include("FEM/param_data_structures.jl") end
@testset "dof maps" begin include("FEM/dof_maps.jl") end
@testset "param FE spaces" begin include("FEM/param_fe_spaces.jl") end
@testset "extensions" begin include("FEM/extensions.jl") end

@testset "rb steady algorithms" begin include("RBSteady/rb_steady.jl") end
@testset "steady diagnostics" begin include("RBSteady/diagnostics.jl") end
@testset "poisson" begin include("RBSteady/poisson.jl") end
@testset "steady lspg" begin include("RBSteady/lspg.jl") end
@testset "steady stokes" begin include("RBSteady/stokes.jl") end
@testset "steady navier-stokes" begin include("RBSteady/navier_stokes.jl") end
@testset "moving poisson" begin include("RBSteady/moving_poisson.jl") end
@testset "moving steady elasticity" begin include("RBSteady/moving_elasticity.jl") end
@testset "moving steady stokes" begin include("RBSteady/moving_stokes.jl") end

@testset "rb transient algorithms" begin include("RBTransient/rb_transient.jl") end
@testset "galerkin" begin include("RBTransient/galerkin.jl") end
@testset "transient diagnostics" begin include("RBTransient/diagnostics.jl") end
@testset "time combinations" begin include("RBTransient/time_combinations.jl") end
@testset "save operator" begin include("RBTransient/save_operator.jl") end
@testset "first order" begin include("RBTransient/first_order.jl") end
@testset "second order" begin include("RBTransient/second_order.jl") end
# @testset "transient lspg" begin include("RBTransient/lspg.jl") end
@testset "heat equation" begin include("RBTransient/heat_equation.jl") end
@testset "unsteady elasticity" begin include("RBTransient/elasticity.jl") end
@testset "unsteady stokes" begin include("RBTransient/stokes.jl") end
@testset "unsteady navier-stokes" begin include("RBTransient/navier_stokes.jl") end
@testset "space only" begin include("RBTransient/space_only.jl") end
@testset "time affine" begin include("RBTransient/time_affine.jl") end

@testset "distributed" begin include("Distributed/debug/runtests.jl") end

end
