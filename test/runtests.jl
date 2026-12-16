using Test
using CommunityMatrices
using LinearAlgebra: Diagonal, I, det, dot, eigvals, norm
using Random: Xoshiro

@testset "CommunityMatrices" begin
    include("test_matrices.jl")
    include("test_timeseries.jl")
    include("test_marss.jl")
    include("test_edm.jl")
    include("test_structural_genz.jl")
    include("test_regression.jl")
    include("test_community.jl")
    include("test_cld_ext.jl")
    include("test_p0_p1.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
