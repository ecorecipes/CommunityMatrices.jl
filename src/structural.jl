# Structural stability of Lotka–Volterra coefficient matrices (Rohr, Saavedra & Bascompte 2014;
# Saavedra et al. 2017) and qualitative analysis of sign patterns (Allesina & Pascual 2008;
# Dambacher et al. 2002, 2003). These are the analyses that need only a matrix, and so apply to
# empirical α matrices and sign patterns as well as to simulated communities.

"""
    feasibility_domain([rng], a::AlphaMatrix; samples = 100_000)

The size of the feasibility domain of `a` (Saavedra et al. 2017): the fraction `Ω` of
directions of the growth-rate vector `r` (uniform on the unit sphere) for which the interior
equilibrium `−A⁻¹ r` is positive, estimated from `samples` random directions. Returns
`(Ω, Ω^(1/S), se)`, with `se` the Monte Carlo standard error of `Ω`. `Ω^(1/S)` is comparable
across community sizes; for `A = −I` it is 1/2.
"""
function feasibility_domain(rng::AbstractRNG, a::AlphaMatrix; samples::Integer = 100_000)
    S = nspecies(a)
    F = lu(a.A)
    hits = 0
    batch = 10_000
    done = 0
    while done < samples
        m = min(batch, samples - done)
        X = -(F \ randn(rng, S, m))
        hits += count(k -> all(>(0), view(X, :, k)), 1:m)
        done += m
    end
    Ω = hits / samples
    return (Ω = Ω, Ω_scaled = Ω^(1 / S), se = sqrt(Ω * (1 - Ω) / samples))
end
feasibility_domain(a::AlphaMatrix; kwargs...) = feasibility_domain(Random.default_rng(), a; kwargs...)

# ─── High-dimensional Genz (1992) structural feasibility volume ───────────────

# Exact standard normal CDF Φ(z) to Float64 machine precision without external deps:
# Marsaglia (2004) power series for |z| <= 4; Laplace continued fraction for |z| > 4.
function _normcdf(z::Float64)
    if isnan(z)
        return NaN
    elseif z < -38.0
        return 0.0
    elseif z > 38.0
        return 1.0
    end
    az = abs(z)
    inv_sqrt2pi = 0.39894228040143267794
    φ = inv_sqrt2pi * exp(-0.5 * az * az)
    if az <= 4.0
        term = az
        s = term
        z2 = az * az
        k = 3
        while true
            term *= z2 / k
            s_new = s + term
            s_new == s && break
            s = s_new
            k += 2
            k > 201 && break
        end
        p_pos = 0.5 + φ * s
        return z >= 0.0 ? p_pos : (1.0 - p_pos)
    else
        # Laplace continued fraction for upper tail Q(az) = 1 - Φ(az)
        cf = 0.0
        for k in 50:-1:1
            cf = k / (az + cf)
        end
        q = φ / (az + cf)
        return z >= 0.0 ? (1.0 - q) : q
    end
end

# Exact inverse standard normal CDF Φ⁻¹(p) to Float64 machine precision:
# Acklam rational initial guess refined by 2 Halley steps using exact _normcdf.
function _norminvcdf(p::Float64)
    if p <= 0.0
        return -Inf
    elseif p >= 1.0
        return Inf
    elseif p == 0.5
        return 0.0
    end
    p_low = 0.02425
    p_high = 1.0 - p_low
    x = if p < p_low
        q = sqrt(-2.0 * log(p))
        (
            (
                (
                    ((-7.784894002430293e-3 * q - 0.3223964580411365) * q - 2.400758277161838) * q -
                        2.549732539343734
                ) * q + 4.374664141464968
            ) * q + 2.938163982698783
        ) /
            (
            (
                ((7.784695709041462e-3 * q + 0.3224671290700398) * q + 2.445134137142996) * q +
                    3.754408661907416
            ) * q + 1.0
        )
    elseif p <= p_high
        q = p - 0.5
        r = q * q
        (
            (
                (
                    ((-39.69683028665376 * r + 220.9460984245205) * r - 275.9285104469687) * r +
                        138.357751867269
                ) * r - 30.66479806614716
            ) * r + 2.506628277459239
        ) * q /
            (
            (
                (
                    ((-54.47609879822406 * r + 161.5858368580409) * r - 155.6989798598866) * r +
                        66.80131188771972
                ) * r - 13.28068155288572
            ) * r + 1.0
        )
    else
        q = sqrt(-2.0 * log(1.0 - p))
        -(
            (
                (
                    ((-7.784894002430293e-3 * q - 0.3223964580411365) * q - 2.400758277161838) * q -
                        2.549732539343734
                ) * q + 4.374664141464968
            ) * q + 2.938163982698783
        ) /
            (
            (
                ((7.784695709041462e-3 * q + 0.3224671290700398) * q + 2.445134137142996) * q +
                    3.754408661907416
            ) * q + 1.0
        )
    end
    # Two Halley iterations polish Acklam's ~1e-9 guess to full IEEE Float64 precision.
    inv_sqrt2pi = 0.39894228040143267794
    for _ in 1:2
        err = _normcdf(x) - p
        φ = inv_sqrt2pi * exp(-0.5 * x * x)
        φ > 0.0 || break
        u = err / φ
        x -= u / (1.0 + 0.5 * x * u)
    end
    return x
end

function _first_primes(k::Int)
    primes = Int[]
    sizehint!(primes, k)
    cand = 2
    while length(primes) < k
        is_p = true
        for p in primes
            p * p > cand && break
            if cand % p == 0
                is_p = false
                break
            end
        end
        is_p && push!(primes, cand)
        cand += (cand == 2 ? 1 : 2)
    end
    return primes
end

# Compute correlation matrix R of Σ = (A' A)⁻¹ via column-normalized QR without forming A'A.
# Scaling columns of A by positive constants leaves the feasibility cone {-A x : x > 0}
# (and hence Ω(A)) invariant while eliminating unit-scale conditioning issues on empirical data.
function _feasibility_corr_matrix(A::AbstractMatrix{<:Real})
    S = checksquare(A, "A")
    An = Matrix{Float64}(A)
    for j in 1:S
        cn = norm(view(An, :, j))
        cn > 0.0 || throw(ArgumentError("column $j of interaction matrix A is zero; feasibility volume is undefined"))
        An[:, j] ./= cn
    end
    F = qr(An)
    R_tri = Matrix{Float64}(F.R)
    min_diag = minimum(abs, diag(R_tri))
    max_diag = maximum(abs, diag(R_tri))
    (max_diag > 0.0 && min_diag > 1.0e-12 * max_diag) ||
        throw(ArgumentError("interaction matrix A is singular; feasibility volume is undefined"))
    # Σ = (An' An)⁻¹ = R⁻¹ R⁻ᵀ; normalize rows of R⁻¹ to unit norm so Corr = B Bᵀ
    Rinv = R_tri \ Matrix{Float64}(I, S, S)
    for i in 1:S
        rn = norm(view(Rinv, i, :))
        rn > 0.0 || throw(ArgumentError("interaction matrix A is numerically singular"))
        Rinv[i, :] ./= rn
    end
    Corr = Rinv * Rinv'
    Corr = 0.5 .* (Corr .+ Corr')
    for i in 1:S
        Corr[i, i] = 1.0
    end
    return Corr
end

"""
    feasibility_volume_genz([rng], A::AbstractMatrix; n_samples = 10_000, n_shifts = 16)
    feasibility_volume_genz([rng], a::AlphaMatrix; n_samples = 10_000, n_shifts = 16)
        -> (Ω, ω, Ω_scaled, se, log_Ω, n_samples)

Compute the structural feasibility domain volume ``\\Omega(A)`` of an ``S``-species
Lotka–Volterra interaction matrix `A` (Saavedra et al. 2017; Song et al. 2018) using the
**Genz (1992)** Cholesky separation-of-variables algorithm with randomized rank-1 lattice
quasi-Monte Carlo shifts (Genz & Bretz 2002):

```math
\\Omega(A) = \\mathbb{P}_{r \\sim \\mathcal{N}(0, I_S)}(-A^{-1} r > 0)
= \\frac{1}{(2\\pi)^{S/2} |\\Sigma|^{1/2}} \\int_{\\mathbb{R}_+^S}
  \\exp\\!\\left(-\\tfrac{1}{2} x^\\top \\Sigma^{-1} x\\right) dx,
\\qquad \\Sigma = (A^\\top A)^{-1}.
```

Unlike naive hit-and-miss spherical sampling ([`feasibility_domain`](@ref)), whose hit rate
decays exponentially with dimension ``S``, Genz's importance-transformed estimator remains
strictly positive and low-variance at ``S = 20+`` species (matching R `mvtnorm::pmvnorm`).

Returns:
- `Ω`: feasibility domain volume (fraction of the unit sphere; ``2^{-S}`` for ``A = -I``);
- `ω` (and alias `Ω_scaled`): per-species normalized structural stability ``\\Omega(A)^{1/S}``
  (`0.5` for ``A = -I``);
- `se`: standard error of `Ω` across the `n_shifts` independent randomized lattice shifts;
- `log_Ω`: ``\\log \\Omega(A)``;
- `n_samples`: total quasi-Monte Carlo evaluations performed.
"""
function feasibility_volume_genz(
        rng::AbstractRNG, A::AbstractMatrix{<:Real};
        n_samples::Integer = 10_000, n_shifts::Integer = 16
    )
    S = checksquare(A, "A")
    nsamp = Int(n_samples)
    nsh = Int(n_shifts)
    nsamp >= 1 || throw(ArgumentError("n_samples must be >= 1, got $nsamp"))
    nsh >= 2 || throw(ArgumentError("n_shifts must be >= 2, got $nsh"))

    if S == 1
        abs(Float64(A[1, 1])) > 0.0 ||
            throw(ArgumentError("interaction matrix A is singular"))
        return (Ω = 0.5, ω = 0.5, Ω_scaled = 0.5, se = 0.0, log_Ω = log(0.5), n_samples = 1)
    end

    Corr = _feasibility_corr_matrix(A)
    if S == 2
        # Exact bivariate orthant probability (Sheppard's theorem): 1/4 + asin(ρ) / (2π)
        ρ = clamp(Corr[1, 2], -1.0, 1.0)
        Ω = 0.25 + asin(ρ) / (2.0 * Float64(pi))
        ω = sqrt(max(Ω, 0.0))
        return (Ω = Ω, ω = ω, Ω_scaled = ω, se = 0.0, log_Ω = log(Ω), n_samples = 1)
    end

    # Lower Cholesky factor C of Corr (Corr = C * C')
    F_chol = cholesky(Symmetric(Corr); check = false)
    if !issuccess(F_chol)
        # Small diagonal jitter if nearly collinear
        Corr_reg = copy(Corr)
        for i in 1:S
            Corr_reg[i, i] += 1.0e-12
        end
        F_chol = cholesky(Symmetric(Corr_reg))
    end
    C = Matrix{Float64}(F_chol.L)

    # Randomized Richtmyer rank-1 lattice with tent (Baker) folding in (S - 1) dimensions
    dim = S - 1
    primes = _first_primes(dim)
    γ = [mod(sqrt(Float64(p)), 1.0) for p in primes]
    n_per = max(1, cld(nsamp, nsh))
    total_evals = n_per * nsh

    shift_means = Vector{Float64}(undef, nsh)
    y = Vector{Float64}(undef, dim)
    Δ = Vector{Float64}(undef, dim)

    for r in 1:nsh
        for j in 1:dim
            Δ[j] = rand(rng)
        end
        acc = 0.0
        for k in 1:n_per
            d_prev = 0.5 # Φ(0) for i = 1
            f_prod = 0.5 # 1 - Φ(0)
            for i in 2:S
                # Tent-folded shifted Richtmyer coordinate in (0, 1)
                u = mod(k * γ[i - 1] + Δ[i - 1], 1.0)
                w = abs(2.0 * u - 1.0)
                p_cond = clamp(d_prev + w * (1.0 - d_prev), 1.0e-15, 1.0 - 1.0e-15)
                y[i - 1] = _norminvcdf(p_cond)

                s = 0.0
                for j in 1:(i - 1)
                    s += C[i, j] * y[j]
                end
                a_i = -s / C[i, i]
                d_i = _normcdf(a_i)
                f_prod *= (1.0 - d_i)
                d_prev = d_i
            end
            acc += f_prod
        end
        shift_means[r] = acc / n_per
    end

    Ω = mean(shift_means)
    se = std(shift_means) / sqrt(nsh)
    ω = Ω > 0.0 ? Ω^(1.0 / S) : 0.0
    return (
        Ω = Ω, ω = ω, Ω_scaled = ω, se = se, log_Ω = Ω > 0.0 ? log(Ω) : -Inf,
        n_samples = total_evals,
    )
end

feasibility_volume_genz(A::AbstractMatrix{<:Real}; kwargs...) =
    feasibility_volume_genz(Random.Xoshiro(1), A; kwargs...)
feasibility_volume_genz(rng::AbstractRNG, a::AlphaMatrix; kwargs...) =
    feasibility_volume_genz(rng, a.A; kwargs...)
feasibility_volume_genz(a::AlphaMatrix; kwargs...) =
    feasibility_volume_genz(Random.Xoshiro(1), a.A; kwargs...)

"""
    structural_vector(a::AlphaMatrix)

The centroid of the feasibility cone of `a`: the normalised sum of the unit columns of `−A`
(Saavedra et al. 2017). Growth-rate vectors along it are the most robustly feasible.
"""
function structural_vector(a::AlphaMatrix)
    V = -a.A
    v = vec(sum(V ./ sqrt.(sum(abs2, V; dims = 1)); dims = 2))
    return v ./ norm(v)
end

"""
    feasibility_angle(a::AlphaMatrix)

The angle in degrees between the growth-rate vector `a.r` and the [`structural_vector`](@ref)
of `a`: a measure of how far the community is from the centre of its feasibility domain
(larger means closer to losing feasibility).
"""
function feasibility_angle(a::AlphaMatrix)
    c = clamp(dot(a.r, structural_vector(a)) / norm(a.r), -1, 1)
    return rad2deg(acos(c))
end

"""
    SignPattern(s::SignedDigraph)

The sign pattern of `s` as a `ResilienceCore.SignPattern`, preserving `S`, `unknown`
([`unknown_links`](@ref)), and taxa labels when recorded. The qualitative analyses,
[`quasi_sign_stability`](@ref) and [`press_sign_determinacy`](@ref), are ResilienceCore's,
applied to it.
"""
SignPattern(s::SignedDigraph) =
    SignPattern(s.S; labels = isempty(s.meta.taxa) ? nothing : s.meta.taxa, unknown = s.unknown)

"""
    sign_diagram(sd::SignedDigraph) -> CausalLoopDiagram
    sign_diagram(x::InteractionMatrix; atol = 1e-12) -> CausalLoopDiagram
    sign_diagram(sp::SignPattern) -> CausalLoopDiagram

Convert a [`SignedDigraph`](@ref), any [`InteractionMatrix`](@ref) (via [`signed_digraph`](@ref)),
or a `ResilienceCore.SignPattern` into a `CausalLoopDiagrams.CausalLoopDiagram` (requires
`using CausalLoopDiagrams`).

Entry `(i, j)` of the interaction matrix is the effect of species `j` on species `i`, so it
becomes a link from factor `j` to factor `i`: `+1` maps to `POSITIVE`, `-1` to `NEGATIVE`,
`unknown_links(sd)[i, j]` to `INDETERMINATE`, and `0` (when not unknown) omits the link
(`NO_EFFECT`). Factor names preserve [`taxa`](@ref) in row order. Use `SignedDigraph(cld)` for
the lossless inverse.
"""
function sign_diagram end

"""
    quasi_sign_stability([rng], s::SignedDigraph; samples = 10_000)

The fraction of matrices with sign pattern `s` and magnitudes uniform on (0, 1) that are stable
(every eigenvalue with negative real part): quasi-sign-stability (Allesina & Pascual 2008).
A diagonal of zeros means no self-regulation. Returns `(fraction, se)`. ResilienceCore's
method on `SignPattern(s)`.
"""
quasi_sign_stability(rng::AbstractRNG, s::SignedDigraph; samples::Integer = 10_000) =
    quasi_sign_stability(rng, SignPattern(s); samples)
quasi_sign_stability(s::SignedDigraph; kwargs...) = quasi_sign_stability(Random.default_rng(), s; kwargs...)

"""
    press_sign_determinacy([rng], s::SignedDigraph; samples = 10_000)

Qualitative press-perturbation analysis (Dambacher et al. 2003; the simulation approach of
QPress): draw matrices with sign pattern `s` and magnitudes uniform on (0, 1), keep the stable
ones, and for each compute the equilibrium response to a sustained increase in each species'
growth, `−J⁻¹`. Returns `(sign, determinacy, stable, labels)`: the most common sign of each
response (an n×n matrix; row: responding species, column: pressed species; 0 when the response
is structurally zero, below 1e-10 of the largest), the fraction of stable draws with that
outcome, the fraction of draws that were stable, and the taxa (or `nothing`).
ResilienceCore's method on `SignPattern(s)`.
"""
press_sign_determinacy(rng::AbstractRNG, s::SignedDigraph; samples::Integer = 10_000) =
    press_sign_determinacy(rng, SignPattern(s); samples)
press_sign_determinacy(s::SignedDigraph; kwargs...) = press_sign_determinacy(Random.default_rng(), s; kwargs...)
