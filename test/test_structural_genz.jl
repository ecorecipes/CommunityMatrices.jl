@testset "High-dimensional Genz structural feasibility volume" begin
    @testset "Exact S = 1, 2, 3 solid-angle identities & agreement with feasibility_domain" begin
        # S = 1: exact Ω = 1/2
        g1 = feasibility_volume_genz([-1.0;;])
        @test g1.Ω == 0.5 && g1.ω == 0.5 && g1.se == 0.0

        # A = -I_S for S = 2, 3, 5, 10, 20: exact Ω = 2^(-S), ω = 1/2!
        for S in (2, 3, 5, 10, 20)
            g = feasibility_volume_genz(
                Xoshiro(11), -Matrix{Float64}(I, S, S);
                n_samples = 4_000
            )
            @test g.Ω ≈ 2.0^(-S) rtol = 1.0e-10
            @test g.ω ≈ 0.5 rtol = 1.0e-10
            @test g.Ω_scaled ≈ 0.5 rtol = 1.0e-10
        end

        # S = 2 exact angle identity: Ω = θ / (2π)
        A2 = [-1.0 -0.45; -0.25 -1.0]
        v1, v2 = -A2[:, 1] ./ norm(A2[:, 1]), -A2[:, 2] ./ norm(A2[:, 2])
        θ2 = acos(clamp(dot(v1, v2), -1.0, 1.0))
        Ω2_exact = θ2 / (2π)
        g2 = feasibility_volume_genz(AlphaMatrix(A2, ones(2)))
        @test g2.Ω ≈ Ω2_exact atol = 1.0e-13
        @test g2.ω ≈ sqrt(Ω2_exact) atol = 1.0e-13
        fd2 = feasibility_domain(Xoshiro(5), AlphaMatrix(A2, ones(2)); samples = 100_000)
        @test abs(g2.Ω - fd2.Ω) < 4 * fd2.se

        # S = 3 exact Van Oosterom–Strackee (1983) spherical triangle solid angle:
        # tan(Ω_ster / 2) = |det([v1 v2 v3])| / (1 + v1⋅v2 + v2⋅v3 + v3⋅v1), Ω = Ω_ster / (4π)
        A3 = [-1.0 -0.35 -0.15; -0.2 -1.0 -0.4; -0.1 -0.25 -1.0]
        V3 = -A3
        for j in 1:3
            V3[:, j] ./= norm(V3[:, j])
        end
        num = abs(det(V3))
        den = 1.0 + dot(V3[:, 1], V3[:, 2]) + dot(V3[:, 2], V3[:, 3]) +
            dot(V3[:, 3], V3[:, 1])
        Ω3_exact = 2.0 * atan(num, den) / (4π)
        g3 = feasibility_volume_genz(
            Xoshiro(17), AlphaMatrix(A3, ones(3));
            n_samples = 16_000
        )
        @test g3.Ω ≈ Ω3_exact atol = 5.0e-5
        @test g3.se < 2.0e-4
        fd3 = feasibility_domain(Xoshiro(9), AlphaMatrix(A3, ones(3)); samples = 100_000)
        @test abs(g3.Ω - fd3.Ω) < 4 * fd3.se
    end

    @testset "High-dimensional scaling (S = 20 competitive community where hit-and-miss fails)" begin
        rng = Xoshiro(2026)
        S = 20
        A20 = -Matrix{Float64}(I, S, S)
        for i in 1:S, j in 1:S
            i == j && continue
            A20[i, j] = -0.15 * rand(rng)
        end
        g20 = feasibility_volume_genz(Xoshiro(3), A20; n_samples = 32_000)
        @test g20.Ω > 0.0
        @test isfinite(g20.log_Ω)
        @test 0.0 < g20.ω < 0.5   # competition shrinks feasibility below independent 0.5
        @test g20.se < 0.15 * g20.Ω

        # Error checks
        @test_throws ArgumentError feasibility_volume_genz(zeros(3, 3))
        @test_throws ArgumentError feasibility_volume_genz(ones(2, 3))
    end
end
