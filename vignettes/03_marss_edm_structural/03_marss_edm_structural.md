# MARSS state-space inference, EDM causality, and high-dimensional structural feasibility
Simon Frost

- [Overview](#overview)
- [1. MARSS state-space inference with missing surveys (Holmes et
  al. 2012)](#1-marss-state-space-inference-with-missing-surveys-holmes-et-al-2012)
- [2. Sugihara et al. (2012): mirage correlations & Convergent Cross
  Mapping](#2-sugihara-et-al-2012-mirage-correlations--convergent-cross-mapping)
- [3. High-dimensional structural feasibility $\Omega(A)$ (Saavedra et
  al. 2017; Song et
  al. 2018)](#3-high-dimensional-structural-feasibility-omegaa-saavedra-et-al-2017-song-et-al-2018)
- [References](#references)

## Overview

Inferring community interaction matrices and stability from real
ecological monitoring poses three recurring challenges:

1.  **Observation noise and missing surveys** bias naive autoregression
    estimates of species interactions. **Multivariate Autoregressive
    State-Space (MARSS)** models (Holmes, Ward & Wills 2012) separate
    process covariance $Q$ from observation error $R$, handle missing
    observations via exact Kalman projection, and yield a discrete-time
    community Jacobian (`marss_jacobian`) directly compatible with every
    `ResilienceCore` stability metric.
2.  **Mirage correlations in nonlinear ecosystems** cause Pearson
    correlation to flip sign or vanish even between strongly coupled
    species. **Empirical Dynamic Modeling (EDM)** (Sugihara & May 1990;
    Sugihara 1994; Sugihara et al. 2012) reconstructs attractor geometry
    via Takens delay embedding, tests for nonlinearity with S-maps, and
    identifies directional causality via **Convergent Cross Mapping
    (CCM)**.
3.  **High-dimensional structural stability:** naive hit-and-miss
    spherical sampling of the Lotka–Volterra feasibility domain
    $\Omega(A)$ fails exponentially above $S \approx 10$ species. The
    **Genz (1992)** separation-of-variables integrator
    (`feasibility_volume_genz`) computes $\Omega(A)$ and
    $\omega(A) = \Omega(A)^{1/S}$ accurately across empirical plant
    networks (Kinlock 2019; Adler et al. 2018), the 11-taxon gut
    microbiota of Stein et al. (2013), and $S = 20+$ species
    communities.

``` julia
using CommunityMatrices
using DataFrames
using LinearAlgebra, Printf, Random, Statistics
using Plots
gr()
```

    Plots.GRBackend()

## 1. MARSS state-space inference with missing surveys (Holmes et al. 2012)

We simulate a 3-species ecological community (resource, herbivore,
predator) monitored over 80 time steps on a log-abundance scale with
observation noise and 12% missing surveys (including two completely
missed sampling campaigns). We compare an unconstrained interaction
model (`B = :unconstrained`) against a non-interacting diagonal null
(`B = :diagonal`) by $\text{AIC}_c$, then pass the fitted interaction
matrix directly to `ResilienceCore` via `marss_jacobian`.

``` julia
rng = Xoshiro(2026)
T_len = 80
taxa_names = ["Resource", "Herbivore", "Predator"]
B_true = [ 0.72 -0.22  0.00;
           0.18  0.65 -0.20;
           0.00  0.16  0.68]
u_true = [0.15, -0.05, -0.08]
q_sd = [0.18, 0.16, 0.14]
r_sd = [0.15, 0.15, 0.12]

X_latent = zeros(Float64, T_len, 3)
x_cur = [0.8, 0.2, -0.3]
for t in 1:T_len
    x_cur = B_true * x_cur .+ u_true .+ q_sd .* randn(rng, 3)
    X_latent[t, :] = x_cur
end

Y_obs = Matrix{Union{Missing,Float64}}(X_latent .+ randn(rng, T_len, 3) .* r_sd')
# Drop ~12% observations including two completely missed surveys at t = 30 and t = 58
for t in (30, 58), j in 1:3
    Y_obs[t, j] = missing
end
for _ in 1:22
    Y_obs[rand(rng, 2:(T_len - 1)), rand(rng, 1:3)] = missing
end

fit_full = fit_marss(Y_obs; B = :unconstrained, Q = :diagonal, R = :diagonal,
                     U = :unequal, max_iter = 600, tol = 1e-6)
fit_diag = fit_marss(Y_obs; B = :diagonal, Q = :diagonal, R = :diagonal,
                     U = :unequal, max_iter = 600, tol = 1e-6)

@printf("Unconstrained B: logLik = %.2f, AICc = %.2f (K = %d, n_obs = %d)\n",
        fit_full.loglik, fit_full.aicc, fit_full.n_params, fit_full.n_obs)
@printf("Diagonal B null: logLik = %.2f, AICc = %.2f (ΔAICc = %+.2f)\n",
        fit_diag.loglik, fit_diag.aicc, fit_diag.aicc - fit_full.aicc)

# Direct bridge to ResilienceCore metrics via discrete-time CommunityMatrices.Jacobian
J_est = marss_jacobian(fit_full; taxa = taxa_names)
J_true = Jacobian(B_true, q_sd; meta = MatrixMetadata(; taxa = taxa_names), time = :discrete)
prof_est = jacobian_profile(J_est)
prof_true = jacobian_profile(J_true)

@printf("Resilience R∞:   estimated = %.3f (true = %.3f)\n", prof_est.Rinf, prof_true.Rinf)
@printf("Reactivity R0:   estimated = %.3f (true = %.3f)\n", prof_est.R0, prof_true.R0)
@printf("Press sens. S:   estimated = %.3f (true = %.3f)\n", prof_est.S, prof_true.S)
@printf("Stoch. invar.:   estimated = %.3f (true = %.3f)\n",
        stochastic_invariability(J_est), stochastic_invariability(J_true))

# Plot observed (with missing gaps), true latent state, and RTS-smoothed estimate ± 1.96 SD
t_grid = 1:T_len
p_list = []
for j in 1:3
    sd_j = [sqrt(fit_full.state_vcov[t][j, j]) for t in t_grid]
    obs_t = [t for t in t_grid if !ismissing(Y_obs[t, j])]
    obs_y = [Float64(Y_obs[t, j]) for t in obs_t]
    pj = plot(t_grid, fit_full.states[:, j]; ribbon = 1.96 .* sd_j, fillalpha = 0.22,
              lw = 2.0, color = :steelblue, label = "MARSS smoothed ± 95% CI",
              xlabel = j == 3 ? "Time step" : "", ylabel = taxa_names[j],
              title = j == 1 ? "MARSS state-space reconstruction across missing surveys" : "")
    plot!(pj, t_grid, X_latent[:, j]; lw = 1.4, ls = :dash, color = :black, label = "True latent")
    scatter!(pj, obs_t, obs_y; ms = 2.6, color = :crimson, alpha = 0.7, label = "Observed")
    vline!(pj, [30, 58]; ls = :dot, color = :gray, label = j == 1 ? "Missed survey" : "")
    push!(p_list, pj)
end
plot(p_list...; layout = (3, 1), size = (860, 620))
```

    Unconstrained B: logLik = -1.80, AICc = 50.43 (K = 21, n_obs = 213)
    Diagonal B null: logLik = -6.75, AICc = 45.94 (ΔAICc = -4.50)
    Resilience R∞:   estimated = 0.250 (true = 0.320)
    Reactivity R0:   estimated = -0.142 (true = -0.272)
    Press sens. S:   estimated = 10.221 (true = 7.926)
    Stoch. invar.:   estimated = 0.184 (true = 0.230)

![](03_marss_edm_structural_files/figure-commonmark/cell-3-output-2.svg)

## 2. Sugihara et al. (2012): mirage correlations & Convergent Cross Mapping

In nonlinear coupled ecosystems, two causally linked species can exhibit
near-zero or sign-reversing linear correlation (**mirage correlation**).
We replicate the coupled logistic benchmark of Sugihara et al. (2012,
*Science* 338:496–500):

$$x_{t+1} = x_t (3.8 - 3.8 x_t), \qquad y_{t+1} = y_t (3.7 - 3.7 y_t - 0.08 x_t),$$

where $x$ unidirectionally forces $y$
($\beta_{yx} = 0.08, \beta_{xy} = 0$). We first confirm low-dimensional
nonlinear determinism via `simplex_projection` and `smap_nonlinearity`,
then run `convergent_cross_mapping` with circular-shift surrogates.

``` julia
N_edm = 220
x_ts = Vector{Float64}(undef, N_edm)
y_ts = Vector{Float64}(undef, N_edm)
x_ts[1], y_ts[1] = 0.4, 0.2
for t in 1:(N_edm - 1)
    x_ts[t + 1] = x_ts[t] * (3.8 - 3.8 * x_ts[t])
    y_ts[t + 1] = y_ts[t] * (3.7 - 3.7 * y_ts[t] - 0.08 * x_ts[t])
end

# Mirage correlation: linear Pearson r is small and unstable across sub-windows!
r_all = cor(x_ts, y_ts)
r_w1 = cor(x_ts[1:40], y_ts[1:40])
r_w2 = cor(x_ts[81:120], y_ts[81:120])
@printf("Linear Pearson r(x, y): overall = %+.3f, t=1..40: %+.3f, t=81..120: %+.3f\n",
        r_all, r_w1, r_w2)

sp = simplex_projection(y_ts; E = 1:6, lib = 1:110, pred = 111:N_edm)
sm = smap_nonlinearity(y_ts; E = sp.E_opt, lib = 1:110, pred = 111:N_edm)
ccm = convergent_cross_mapping(x_ts, y_ts; E = 2, lib_sizes = [20, 45, 80, 120, 160, 200],
                               n_samples = 40, rng = Xoshiro(42), n_surrogates = 99)

@printf("Simplex optimal E = %d (ρ = %.4f)\n", sp.E_opt, sp.best_rho)
@printf("S-map nonlinearity: ρ(θ=0) = %.3f -> max ρ(θ=%.1f) = %.3f (Δρ = +%.3f, nonlinear=%s)\n",
        sm.rho_linear, sm.theta_opt, sm.rho_max, sm.delta_rho, sm.nonlinear)
@printf("CCM x → y (M_y xmap x): ρ(20)=%.3f -> ρ(200)=%.3f (converged=%s, p=%.3f)\n",
        ccm.rho_x_causes_y[1], ccm.rho_x_causes_y[end], ccm.converged_x_causes_y, ccm.p_x_causes_y)
@printf("CCM y → x (M_x xmap y): ρ(20)=%.3f -> ρ(200)=%.3f (converged=%s, p=%.3f)\n",
        ccm.rho_y_causes_x[1], ccm.rho_y_causes_x[end], ccm.converged_y_causes_x, ccm.p_y_causes_x)

p_sm = plot(sm.thetas, sm.rho; lw = 2.2, marker = :circle, color = :darkorange,
            xlabel = "Localisation θ", ylabel = "Forecast skill ρ",
            title = "S-map nonlinearity test (E = $(sp.E_opt))", label = "y_t S-map")

p_ccm = plot(ccm.lib_sizes, ccm.rho_x_causes_y; ribbon = 1.96 .* ccm.se_x_causes_y,
             fillalpha = 0.2, lw = 2.4, marker = :circle, color = :forestgreen,
             xlabel = "Library size L", ylabel = "Cross-map skill ρ",
             title = "Convergent Cross Mapping (x → y only)",
             label = "x causes y (M_y → x)")
plot!(p_ccm, ccm.lib_sizes, ccm.rho_y_causes_x; ribbon = 1.96 .* ccm.se_y_causes_x,
      fillalpha = 0.2, lw = 2.4, ls = :dash, marker = :square, color = :crimson,
      label = "y causes x (M_x → y)")

plot(p_sm, p_ccm; layout = (1, 2), size = (920, 380))
```

    Linear Pearson r(x, y): overall = -0.005, t=1..40: -0.038, t=81..120: +0.026
    Simplex optimal E = 1 (ρ = 0.9967)
    S-map nonlinearity: ρ(θ=0) = 0.814 -> max ρ(θ=8.0) = 0.998 (Δρ = +0.184, nonlinear=true)
    CCM x → y (M_y xmap x): ρ(20)=0.044 -> ρ(200)=0.574 (converged=true, p=0.010)
    CCM y → x (M_x xmap y): ρ(20)=-0.042 -> ρ(200)=-0.084 (converged=false, p=0.870)

![](03_marss_edm_structural_files/figure-commonmark/cell-4-output-2.svg)

## 3. High-dimensional structural feasibility $\Omega(A)$ (Saavedra et al. 2017; Song et al. 2018)

For an $S$-species Lotka–Volterra community $\dot{N} = N(r + A N)$, the
structural feasibility domain $\Omega(A)$ is the fraction of intrinsic
growth-rate directions yielding a positive interior equilibrium
$N^* = -A^{-1} r > 0$, equal to the $S$-dimensional normal orthant
probability with covariance $\Sigma = (A^\top A)^{-1}$. Because
$\Omega(A)$ scales like $\omega^S$ (often $< 10^{-8}$ for $S \ge 12$),
naive spherical hit-and-miss sampling (`feasibility_domain`) returns
zero hits, whereas Genz’s (1992) separation-of-variables quasi-Monte
Carlo estimator (`feasibility_volume_genz`) remains accurate to
$S = 20+$ species.

We evaluate `feasibility_volume_genz` across:

- all 25 empirical plant networks in **Kinlock (2019)**
  ($S = 3\text{–}8$),
- the 11-taxon mouse gut microbiota of **Stein et al. (2013)**
  ($S = 11$, where `feasibility_domain` struggles), and
- synthetic competitive communities from $S = 2$ up to $S = 20$.

``` julia
data_dir = joinpath(pkgdir(CommunityMatrices), "data")
kinlock = read_kinlock(joinpath(data_dir, "kinlock2019", "Data_PlantInteractionNetworks.csv"))
stein = read_stein(joinpath(data_dir, "stein2013"))

# 1. Empirical Kinlock (2019) plant communities: Genz vs hit-and-miss Monte Carlo
kin_S = Int[]
kin_om_genz = Float64[]
kin_om_mc = Float64[]
for net in kinlock
    a = alpha_from_rii(net)
    g = feasibility_volume_genz(Xoshiro(1), a; n_samples = 8_000)
    m = feasibility_domain(Xoshiro(1), a; samples = 40_000)
    push!(kin_S, nspecies(a))
    push!(kin_om_genz, g.ω)
    push!(kin_om_mc, m.Ω_scaled)
end
@printf("Kinlock (2019) 25 networks: max |ω_Genz - ω_MC| = %.4f, median ω = %.3f\n",
        maximum(abs.(kin_om_genz .- kin_om_mc)), median(kin_om_genz))

# 2. Stein et al. (2013) 11-taxon gut microbiota
g_stein = feasibility_volume_genz(Xoshiro(7), stein.alpha; n_samples = 16_000)
@printf("Stein et al. (2013) 11-taxon gut microbiota: Ω = %.3e (± %.2e), ω = Ω^(1/11) = %.4f\n",
        g_stein.Ω, g_stein.se, g_stein.ω)

# 3. Scaling experiment: S = 2..20 competitive communities
S_vals = [2, 4, 6, 8, 10, 12, 15, 20]
rng_s = Xoshiro(99)
om_genz_scale = Float64[]
Om_genz_scale = Float64[]
for S in S_vals
    A_s = -Matrix{Float64}(I, S, S)
    for i in 1:S, j in 1:S
        i == j && continue
        A_s[i, j] = -0.25 * rand(rng_s) / sqrt(S)
    end
    gs = feasibility_volume_genz(Xoshiro(3), A_s; n_samples = 16_000)
    push!(Om_genz_scale, gs.Ω)
    push!(om_genz_scale, gs.ω)
    @printf("  S = %2d: Ω = %.3e (± %.1e), ω = %.4f\n", S, gs.Ω, gs.se, gs.ω)
end

p_k = scatter(kin_om_mc, kin_om_genz; ms = 5, color = :teal,
              xlabel = "Hit-and-miss ω = Ω^(1/S)", ylabel = "Genz (1992) ω = Ω^(1/S)",
              title = "Kinlock (2019) 25 plant networks", label = "Empirical networks")
plot!(p_k, [0.1, 0.7], [0.1, 0.7]; ls = :dash, color = :black, label = "1:1 line")

p_sc = plot(S_vals, log10.(Om_genz_scale); lw = 2.4, marker = :circle, color = :purple,
            xlabel = "Community richness S", ylabel = "log₁₀ Ω(A)",
            title = "Genz scaling to S = 20 species", label = "Competitive community")
plot!(p_sc, S_vals, S_vals .* log10(0.5); lw = 1.8, ls = :dash, color = :gray,
      label = "Non-interacting 2⁻ˢ")

plot(p_k, p_sc; layout = (1, 2), size = (920, 380))
```

    Kinlock (2019) 25 networks: max |ω_Genz - ω_MC| = 0.0164, median ω = 0.467
    Stein et al. (2013) 11-taxon gut microbiota: Ω = 1.341e-08 (± 7.42e-09), ω = Ω^(1/11) = 0.1924
      S =  2: Ω = 2.327e-01 (± 0.0e+00), ω = 0.4824
      S =  4: Ω = 3.743e-02 (± 2.4e-06), ω = 0.4399
      S =  6: Ω = 5.412e-03 (± 1.1e-06), ω = 0.4190
      S =  8: Ω = 8.194e-04 (± 2.2e-07), ω = 0.4113
      S = 10: Ω = 1.308e-04 (± 7.7e-08), ω = 0.4089
      S = 12: Ω = 1.207e-05 (± 1.7e-08), ω = 0.3892
      S = 15: Ω = 5.255e-07 (± 1.5e-09), ω = 0.3814
      S = 20: Ω = 2.494e-09 (± 1.0e-11), ω = 0.3714

![](03_marss_edm_structural_files/figure-commonmark/cell-5-output-2.svg)

## References

- Genz, A. (1992). Numerical computation of multivariate normal
  probabilities. *Journal of Computational and Graphical Statistics*,
  1(2), 141–149.
- Holmes, E. E., Ward, E. J., & Wills, K. (2012). MARSS: Multivariate
  Autoregressive State-Space Models for analyzing time-series data. *The
  R Journal*, 4(1), 11–19.
- Kinlock, N. L. (2019). A meta-analysis of plant interaction networks.
  *Ecology*, 100, e02728.
- Saavedra, S., Rohr, R. P., Bascompte, J., Godoy, O., Kraft, N. J., &
  Levine, J. M. (2017). A structural approach for understanding
  multispecies coexistence. *Ecological Monographs*, 87(3), 470–486.
- Song, C., Rohr, R. P., & Saavedra, S. (2018). A guideline to study the
  feasibility domain of multi-trophic and changing ecological
  communities. *Journal of Theoretical Biology*, 450, 30–36.
- Stein, R. R., Bucci, V., Toussaint, N. C., et al. (2013). Ecological
  modeling from time-series inference: insight into dynamics and
  stability of intestinal microbiota. *PLoS Computational Biology*,
  9(12), e1003388.
- Sugihara, G., & May, R. M. (1990). Nonlinear forecasting as a way of
  distinguishing chaos from measurement error in time series. *Nature*,
  344, 734–741.
- Sugihara, G. (1994). Nonlinear forecasting for the classification of
  natural time series. *Phil. Trans. R. Soc. A*, 348, 477–495.
- Sugihara, G., May, R., Ye, H., et al. (2012). Detecting causality in
  complex ecosystems. *Science*, 338(6106), 496–500.
