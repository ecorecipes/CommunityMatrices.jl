using Statistics: mean

@testset "MARSS multivariate autoregressive state-space models" begin
    @testset "Synthetic complete 2-species recovery & resilience bridge" begin
        rng = Xoshiro(2026)
        T = 120
        B_true = [0.75 -0.15; 0.1 0.65]
        u_true = [0.1, -0.05]
        q_sd = [0.2, 0.15]
        r_sd = [0.1, 0.12]
        X = zeros(Float64, T, 2)
        xp = [0.5, -0.3]
        for t in 1:T
            xc = B_true * xp .+ u_true .+ q_sd .* randn(rng, 2)
            X[t, :] = xc
            xp = xc
        end
        Y = X .+ randn(rng, T, 2) .* r_sd'

        fit = fit_marss(
            Y; B = :unconstrained, Q = :diagonal, R = :diagonal, U = :unequal,
            max_iter = 600, tol = 1.0e-7
        )
        @test fit isa MARSSFit
        @test fit.converged
        @test size(fit.states) == (T, 2)
        @test length(fit.state_vcov) == T
        @test isfinite(fit.loglik) && isfinite(fit.aic) && isfinite(fit.aicc)
        @test maximum(abs, fit.B .- B_true) < 0.18
        @test maximum(abs, fit.U .- u_true) < 0.15
        # Smoothed states track true latent states closely
        @test sqrt(mean(abs2, fit.states .- X)) < 0.12

        # Direct ecosystem bridge to CommunityMatrices.Jacobian & ResilienceCore metrics
        J = marss_jacobian(fit; taxa = ["Prey", "Predator"])
        @test J isa Jacobian
        @test J.time === :discrete
        @test taxa(J) == ["Prey", "Predator"]
        @test isstable(J)
        @test resilience(J) > 0.0
        @test isfinite(reactivity(J))
        @test isfinite(press_sensitivity(J))
        @test isfinite(stochastic_invariability(J))
        prof = jacobian_profile(J)
        @test prof.Rinf ≈ resilience(J)
    end

    @testset "Missing observations (partial & completely missing time steps)" begin
        rng = Xoshiro(42)
        T = 60
        B_true = [0.7 0.0; 0.0 0.65]
        X = zeros(Float64, T, 2)
        xp = [1.0, -1.0]
        for t in 1:T
            xc = B_true * xp .+ 0.2 .* randn(rng, 2)
            X[t, :] = xc
            xp = xc
        end
        Y = Matrix{Union{Missing, Float64}}(X .+ 0.1 .* randn(rng, T, 2))
        Y[10, 1] = missing
        Y[20, 1] = missing
        Y[20, 2] = missing   # completely missing survey
        Y[35, 2] = missing
        Y[48, 1] = missing

        fit = fit_marss(
            Y; B = :diagonal, Q = :diagonal, R = :diagonal, U = :zero,
            max_iter = 400, tol = 1.0e-6
        )
        @test fit.converged
        @test fit.n_obs == 2 * T - 5
        @test all(isfinite, fit.states)
        # Missing time step has larger smoothed state variance than observed neighbors
        @test fit.state_vcov[20][1, 1] > fit.state_vcov[19][1, 1]
        @test fit.B[1, 2] == 0.0 && fit.B[2, 1] == 0.0
        @test all(==(0.0), fit.U)
    end

    @testset "Constraint combinations (identity B, equalvarcov R, zero R, scaling A with Z)" begin
        rng = Xoshiro(99)
        T = 50
        # 1 latent stock observed by 2 survey series with offset a = [0.0, 0.8]
        x = cumsum(0.05 .+ 0.2 .* randn(rng, T))
        Y = hcat(x .+ 0.1 .* randn(rng, T), x .+ 0.8 .+ 0.15 .* randn(rng, T))
        Z = reshape([1.0, 1.0], 2, 1)
        fit_sc = fit_marss(
            Y; B = :identity, Q = :diagonal, R = :equalvarcov, U = :equal,
            A = :scaling, Z = Z, max_iter = 400, tol = 1.0e-6
        )
        @test size(fit_sc.states) == (T, 1)
        @test fit_sc.B == ones(1, 1)
        @test fit_sc.A[1] == 0.0
        @test abs(fit_sc.A[2] - 0.8) < 0.2
        @test fit_sc.R[1, 1] ≈ fit_sc.R[2, 2]

        # R = :zero (exact state observation) recovers OLS VAR(1)
        Y2 = zeros(Float64, T, 2)
        for t in 2:T
            Y2[t, :] = [0.6 -0.1; 0.1 0.5] * Y2[t - 1, :] .+ 0.2 .* randn(rng, 2)
        end
        fit_r0 = fit_marss(
            Y2; B = :unconstrained, Q = :unconstrained, R = :zero, U = :unequal,
            max_iter = 200
        )
        @test all(==(0.0), fit_r0.R)
        @test maximum(abs, fit_r0.states .- Y2) < 1.0e-10

        # Validation errors
        @test_throws ArgumentError MARSSSpec(B = :bogus)
        @test_throws ArgumentError MARSSSpec(Q = :bogus)
        @test_throws ArgumentError MARSSSpec(R = :bogus)
        @test_throws ArgumentError MARSSSpec(U = :bogus)
        @test_throws ArgumentError MARSSSpec(A = :bogus)
        @test_throws ArgumentError fit_marss(zeros(2, 2))
    end
end
