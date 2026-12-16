using Test
using CommunityMatrices
using EcologicalInterfaces: StructuralStabilityResilience, ResilienceEstimate, evaluate_resilience
using LinearAlgebra: Diagonal, I, eigvals
using Random: Xoshiro

@testset "Priority 0 fix & Priority 1 upgrades (StructuralStabilityResilience, niche-fitness, R*, QSS)" begin
    @testset "EcologicalInterfaces.evaluate_resilience(::StructuralStabilityResilience, ::AlphaMatrix)" begin
        A = [-1.0 -0.2; -0.3 -1.0]
        r = [1.0, 1.0]
        a = AlphaMatrix(A, r; meta = MatrixMetadata(taxa = ["sp1", "sp2"]))
        est = evaluate_resilience(StructuralStabilityResilience(), a; rng = Xoshiro(7))
        @test est isa ResilienceEstimate
        @test est.endpoint === :structural_feasibility
        @test est.definition isa StructuralStabilityResilience
        fv = feasibility_volume_genz(Xoshiro(7), a)
        @test est.value ≈ fv.Ω atol = 1.0e-12
        @test est.metadata.ω ≈ fv.ω atol = 1.0e-12
        @test est.metadata.isfeasible === true
        @test est.metadata.nspecies == 2
        @test est.metadata.feasibility_angle ≈ feasibility_angle(a) atol = 1.0e-12

        # Also works on GLVCommunity
        c = GLVCommunity(a, [0.1, 0.1])
        est_c = evaluate_resilience(StructuralStabilityResilience(), c; rng = Xoshiro(7))
        @test est_c isa ResilienceEstimate
        @test est_c.value ≈ est.value atol = 1.0e-12
    end

    @testset "General niche_fitness_decomposition(::AlphaMatrix)" begin
        # Symmetric stable coexistence: α11 = α22 = 1, α12 = α21 = 0.4 => ρ = 0.4, f12 = r1/r2
        A = [-1.0 -0.4; -0.4 -1.0]
        r = [1.2, 1.0]
        a = AlphaMatrix(A, r)
        nf = niche_fitness_decomposition(a)
        @test nf.rho ≈ 0.4 atol = 1.0e-12
        @test nf.niche_diff ≈ 0.6 atol = 1.0e-12
        @test nf.fitness_ratio_12 ≈ 1.2 atol = 1.0e-12
        @test nf.coexists_by_chesson === true
        @test nf.priority_effect === false
        @test nf.isfeasible === true
        @test nf.structural_niche_difference > 0.0

        # Priority effect: interspecific > intraspecific (ρ = 1.5 > 1, 1/ρ < f12 < ρ)
        A_prio = [-1.0 -1.5; -1.5 -1.0]
        a_prio = AlphaMatrix(A_prio, [1.1, 1.0])
        nf_prio = niche_fitness_decomposition(a_prio)
        @test nf_prio.rho ≈ 1.5 atol = 1.0e-12
        @test nf_prio.niche_diff ≈ -0.5 atol = 1.0e-12
        @test nf_prio.coexists_by_chesson === false
        @test nf_prio.priority_effect === true

        # Multispecies (S = 3)
        A3 = [-1.0 -0.2 -0.1; -0.2 -1.0 -0.3; -0.1 -0.3 -1.0]
        a3 = AlphaMatrix(A3, [1.0, 1.0, 1.0])
        nf3 = niche_fitness_decomposition(a3; rng = Xoshiro(3), n_samples = 2_000)
        @test size(nf3.niche_overlap) == (3, 3)
        @test nf3.niche_overlap[1, 2] ≈ 0.2 atol = 1.0e-12
        @test nf3.niche_difference[2, 3] ≈ 0.7 atol = 1.0e-12
        @test nf3.structural_niche_difference > 0.0
        @test nf3.isfeasible === true
    end

    @testset "rstar_thresholds (invasion vs Allee fold)" begin
        # Standard Monod consumer: g(R) = e * a * R / (K + R) - m
        # 0.5 * 1.0 * R / (0.5 + R) - 0.25 = 0 => R* = 0.5
        g1(R) = 0.5 * R / (0.5 + R) - 0.25
        res1 = rstar_thresholds(g1; R_bounds = (0.0, 5.0))
        @test res1.R_star_inv ≈ 0.5 atol = 1.0e-9
        @test res1.R_star_fold ≈ 0.5 atol = 1.0e-9
        @test res1.allee_gap ≈ 0.0 atol = 1.0e-12
        @test res1.has_allee_wedge === false

        # Allee consumer: invasion at x=0 needs R > 0.8; positive-density peak needs R > 0.45
        g2_inv(R) = 0.5 * R / (0.5 + R) - 0.3076923076923077 # root at R = 0.8
        g2_max(R) = 0.5 * R / (0.5 + R) - 0.2368421052631579 # root at R = 0.45
        res2 = rstar_thresholds(g2_inv; g_max = g2_max, R_bounds = (0.0, 5.0))
        @test res2.R_star_inv ≈ 0.8 atol = 1.0e-8
        @test res2.R_star_fold ≈ 0.45 atol = 1.0e-8
        @test res2.allee_gap ≈ 0.35 atol = 1.0e-8
        @test res2.has_allee_wedge === true

        # Multi-species comparison: species 1 wins invasion (0.5 < 0.8), species 2 has lower fold (0.45 < 0.5)
        multi = rstar_thresholds([g1, (g_inv = g2_inv, g_max = g2_max)]; R_bounds = (0.0, 5.0))
        @test multi.winner_inv == 1
        @test multi.winner_fold == 2
        @test length(multi.per_species) == 2
    end

    @testset "effective_interaction_matrix (QSS Schur complement)" begin
        # 2 consumers + 1 shared resource pool
        J = [
            -0.4   0.0   0.8
             0.0  -0.3   0.6
            -0.5  -0.4  -1.0
        ]
        eq = [0.8, 0.5, 0.6]
        j = Jacobian(J, eq; meta = MatrixMetadata(taxa = ["x1", "x2", "R"]))
        eff = effective_interaction_matrix(j, 1:2, 3:3)

        expected_indirect = -[0.8; 0.6] * ((-1.0) \ [-0.5 -0.4])
        expected_Jeff = J[1:2, 1:2] .+ expected_indirect
        @test eff.resource_stable === true
        @test eff.indirect_effect ≈ expected_indirect atol = 1.0e-12
        @test matrix(eff.J_eff) ≈ expected_Jeff atol = 1.0e-12
        @test taxa(eff.J_eff) == ["x1", "x2"]
        @test eff.alpha isa AlphaMatrix
        # Effective competitive off-diagonals are negative (exploitative competition via R)
        @test eff.A_eff[1, 2] < 0.0
        @test eff.A_eff[2, 1] < 0.0
        # Equilibrium of eff.alpha recovers consumer equilibrium exactly
        @test equilibrium(eff.alpha) ≈ eq[1:2] atol = 1.0e-12
        @test isfeasible(eff.alpha) === true
        # Works seamlessly with StructuralStabilityResilience!
        est = evaluate_resilience(StructuralStabilityResilience(), eff.alpha)
        @test est.value > 0.0
    end
end
