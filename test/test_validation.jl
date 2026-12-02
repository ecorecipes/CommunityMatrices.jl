using JSON

@testset "Cross-language validation (R MARSS 3.11.10, rEDM 2.0.2, mvtnorm)" begin
    fix_dir = joinpath(@__DIR__, "fixtures", "validation")
    inp = JSON.parsefile(joinpath(fix_dir, "shared_inputs.json"))
    rref = JSON.parsefile(joinpath(fix_dir, "r_community_reference.json"))

    function _jmat_float(rows)
        nr, nc = length(rows), length(rows[1])
        M = Matrix{Float64}(undef, nr, nc)
        for i in 1:nr, j in 1:nc
            M[i, j] = Float64(rows[i][j])
        end
        return M
    end

    function _jmat_missing(rows)
        nr, nc = length(rows), length(rows[1])
        M = Matrix{Union{Missing, Float64}}(undef, nr, nc)
        for i in 1:nr, j in 1:nc
            v = rows[i][j]
            M[i, j] = v === nothing ? missing : Float64(v)
        end
        return M
    end

    @testset "Fixture provenance" begin
        @test rref["provenance"]["MARSS"] == "3.11.10"
        @test rref["provenance"]["rEDM"] == "2.0.2"
        @test startswith(rref["provenance"]["mvtnorm"], "1.")
    end

    @testset "R MARSS 3.11.10: complete data (unconstrained & constrained)" begin
        Y = _jmat_float(inp["marss_complete"]["Y"])

        fit1 = fit_marss(
            Y; B = :unconstrained, Q = :diagonal, R = :diagonal, U = :unequal,
            max_iter = 2000, tol = 1.0e-9
        )
        r1 = rref["marss_complete_unconstrained"]
        @test fit1.loglik ≈ Float64(r1["loglik"]) atol = 1.0e-4
        @test fit1.aic ≈ Float64(r1["aic"]) atol = 1.0e-3
        @test fit1.aicc ≈ Float64(r1["aicc"]) atol = 1.0e-3
        @test fit1.B ≈ _jmat_float(r1["B"]) atol = 2.0e-3
        @test fit1.U ≈ Float64.(r1["U"]) atol = 2.0e-3
        @test fit1.Q ≈ _jmat_float(r1["Q"]) atol = 2.0e-3
        @test fit1.R ≈ _jmat_float(r1["R"]) atol = 2.0e-3
        @test fit1.states ≈ _jmat_float(r1["states"]) atol = 3.0e-3

        fit2 = fit_marss(
            Y; B = :diagonal, Q = :diagonal, R = :equalvarcov, U = :equal,
            max_iter = 2000, tol = 1.0e-9
        )
        r2 = rref["marss_complete_diag_equal"]
        @test fit2.loglik ≈ Float64(r2["loglik"]) atol = 1.0e-4
        @test fit2.aic ≈ Float64(r2["aic"]) atol = 1.0e-3
        @test fit2.B ≈ _jmat_float(r2["B"]) atol = 2.0e-3
        @test fit2.U ≈ Float64.(r2["U"]) atol = 2.0e-3
        @test fit2.Q ≈ _jmat_float(r2["Q"]) atol = 2.0e-3
        @test fit2.R ≈ _jmat_float(r2["R"]) atol = 2.0e-3
        @test fit2.states ≈ _jmat_float(r2["states"]) atol = 3.0e-3
    end

    @testset "R MARSS 3.11.10: missing observations (partial & full missing time steps)" begin
        Ym = _jmat_missing(inp["marss_missing"]["Y"])
        fitm = fit_marss(
            Ym; B = :unconstrained, Q = :diagonal, R = :diagonal, U = :unequal,
            max_iter = 2000, tol = 1.0e-9
        )
        rm = rref["marss_missing_unconstrained"]
        @test fitm.loglik ≈ Float64(rm["loglik"]) atol = 1.0e-4
        @test fitm.aic ≈ Float64(rm["aic"]) atol = 1.0e-3
        @test fitm.aicc ≈ Float64(rm["aicc"]) atol = 1.0e-3
        @test fitm.B ≈ _jmat_float(rm["B"]) atol = 3.0e-3
        @test fitm.U ≈ Float64.(rm["U"]) atol = 3.0e-3
        @test fitm.Q ≈ _jmat_float(rm["Q"]) atol = 3.0e-3
        @test fitm.R ≈ _jmat_float(rm["R"]) atol = 3.0e-3
        @test fitm.states ≈ _jmat_float(rm["states"]) atol = 5.0e-3
    end

    @testset "R rEDM 2.0.2: Simplex, SMap & CCM on Sugihara et al. (2012) coupled logistic" begin
        ed_in = inp["edm_coupled_logistic"]
        ed_ref = rref["edm"]
        x_bi = Float64.(ed_in["x_bi"])
        y_bi = Float64.(ed_in["y_bi"])
        x_uni = Float64.(ed_in["x_uni"])
        y_uni = Float64.(ed_in["y_uni"])
        x_lin = Float64.(ed_in["x_lin"])
        lib = 1:Int(ed_in["lib_end"])
        pred = Int(ed_in["pred_start"]):length(x_bi)
        E_range = Int.(ed_in["E_range"])
        thetas = Float64.(ed_in["thetas"])
        Ls = Int.(ed_in["ccm_lib_sizes"])

        sp = simplex_projection(x_bi; E = E_range, tau = 1, tp = 1, lib = lib, pred = pred)
        @test sp.rho ≈ Float64.(ed_ref["simplex_rho"]) atol = 1.0e-6
        @test sp.mae ≈ Float64.(ed_ref["simplex_mae"]) atol = 1.0e-6
        @test sp.rmse ≈ Float64.(ed_ref["simplex_rmse"]) atol = 1.0e-6

        sm_bi = smap_nonlinearity(
            x_bi; E = 2, tau = 1, tp = 1, thetas = thetas,
            lib = lib, pred = pred
        )
        @test sm_bi.rho ≈ Float64.(ed_ref["smap_rho_bi"]) atol = 1.0e-6
        @test sm_bi.rmse ≈ Float64.(ed_ref["smap_rmse_bi"]) atol = 1.0e-6
        @test sm_bi.nonlinear

        sm_lin = smap_nonlinearity(
            x_lin; E = 2, tau = 1, tp = 1, thetas = thetas,
            lib = lib, pred = pred
        )
        @test sm_lin.rho ≈ Float64.(ed_ref["smap_rho_lin"]) atol = 1.0e-6

        ccm_bi = convergent_cross_mapping(
            x_bi, y_bi; E = 2, tau = 1, tp = 0,
            lib_sizes = Ls, n_samples = 40, rng = Xoshiro(42)
        )
        @test ccm_bi.converged_x_causes_y
        @test maximum(abs, ccm_bi.rho_x_causes_y .- Float64.(ed_ref["ccm_bi_x_causes_y"])) <
            0.06
        @test maximum(abs, ccm_bi.rho_y_causes_x .- Float64.(ed_ref["ccm_bi_y_causes_x"])) <
            0.08

        ccm_uni = convergent_cross_mapping(
            x_uni, y_uni; E = 2, tau = 1, tp = 0,
            lib_sizes = Ls, n_samples = 40, rng = Xoshiro(42)
        )
        @test ccm_uni.converged_x_causes_y
        @test !ccm_uni.converged_y_causes_x
        @test maximum(
            abs,
            ccm_uni.rho_x_causes_y .- Float64.(ed_ref["ccm_uni_x_causes_y"])
        ) <
            0.06
        @test abs(ccm_uni.rho_y_causes_x[end]) < 0.15
    end

    @testset "R mvtnorm::pmvnorm (GenzBretz): S = 2, 3, 5, 10, 15 structural feasibility" begin
        for nm in ("S2", "S3", "S5", "S10", "S15")
            A = _jmat_float(inp["structural_matrices"][nm])
            ref = rref["structural_genz"][nm]
            res = feasibility_volume_genz(Xoshiro(77), A; n_samples = 24_000)
            ref_Om = Float64(ref["Omega"])
            ref_om = Float64(ref["omega_scaled"])
            @test isapprox(res.Ω, ref_Om; rtol = 5.0e-3, atol = 1.0e-6)
            @test isapprox(res.ω, ref_om; rtol = 1.0e-3, atol = 1.0e-5)
        end
    end
end
