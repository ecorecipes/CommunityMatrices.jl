@testset "Empirical Dynamic Modeling (EDM: Simplex, S-map, CCM)" begin
    @testset "delay_embedding" begin
        x = collect(1.0:10.0)
        M = delay_embedding(x, 3; tau = 2)
        @test size(M) == (6, 3)
        @test M[1, :] == [5.0, 3.0, 1.0]
        @test M[end, :] == [10.0, 8.0, 6.0]
        @test_throws ArgumentError delay_embedding(x, 0)
        @test_throws ArgumentError delay_embedding(x, 3; tau = 0)
        @test_throws ArgumentError delay_embedding([1.0, 2.0], 4)
    end

    @testset "simplex_projection & smap_nonlinearity: chaotic logistic vs linear AR(2)" begin
        # Deterministic chaotic logistic map x_{t+1} = 3.8 x_t (1 - x_t): low-D nonlinear!
        N = 200
        x_log = Vector{Float64}(undef, N)
        x_log[1] = 0.4
        for t in 1:(N - 1)
            x_log[t + 1] = 3.8 * x_log[t] * (1.0 - x_log[t])
        end
        sp = simplex_projection(x_log; E = 1:6, lib = 1:100, pred = 101:200)
        @test length(sp.rho) == 6
        @test sp.best_rho > 0.99
        @test sp.E_opt in (1, 2)

        sp1 = simplex_projection(x_log; E = 2, lib = 1:100, pred = 101:200)
        @test sp1.rho > 0.99
        @test length(sp1.observations) == length(sp1.predictions)

        sm_nl = smap_nonlinearity(x_log; E = 2, lib = 1:100, pred = 101:200)
        @test sm_nl.nonlinear
        @test sm_nl.delta_rho > 0.2
        @test sm_nl.rho_max > 0.98

        # Linear stochastic AR(2) process: S-map should NOT show large nonlinear gain
        rng = Xoshiro(321)
        x_ar = zeros(Float64, 250)
        for t in 3:250
            x_ar[t] = 0.7 * x_ar[t - 1] - 0.25 * x_ar[t - 2] + 0.3 * randn(rng)
        end
        sm_lin = smap_nonlinearity(x_ar; E = 2, lib = 1:125, pred = 126:250)
        @test sm_lin.delta_rho < 0.05
    end

    @testset "convergent_cross_mapping: Sugihara et al. (2012) unidirectional & bidirectional" begin
        # Unidirectional chaotic x -> y (beta_xy = 0, beta_yx = 0.08, r_x = 3.8, r_y = 3.7):
        # M_y -> x converges strongly; M_x -> y does not (no generalized synchrony).
        N = 200
        x = Vector{Float64}(undef, N)
        y = Vector{Float64}(undef, N)
        x[1], y[1] = 0.4, 0.2
        for t in 1:(N - 1)
            x[t + 1] = x[t] * (3.8 - 3.8 * x[t])
            y[t + 1] = y[t] * (3.7 - 3.7 * y[t] - 0.08 * x[t])
        end
        ccm = convergent_cross_mapping(
            x, y; E = 2, lib_sizes = [20, 50, 100, 180],
            n_samples = 25, rng = Xoshiro(7), n_surrogates = 29
        )
        @test ccm.converged_x_causes_y
        @test !ccm.converged_y_causes_x
        @test ccm.rho_x_causes_y[end] > 0.5
        @test ccm.rho_x_causes_y[end] > ccm.rho_x_causes_y[1] + 0.25
        @test abs(ccm.rho_y_causes_x[end]) < 0.2
        @test ccm.p_x_causes_y < 0.05

        @test_throws DimensionMismatch convergent_cross_mapping(x, y[1:100]; E = 2)
        @test_throws ArgumentError convergent_cross_mapping(x, y; E = 0)
    end
end
