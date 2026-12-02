using JET
using CommunityMatrices
using Test

@testset "JET static analysis" begin
    JET.test_package(CommunityMatrices; target_modules = (CommunityMatrices,), toplevel_logger = nothing)
end
