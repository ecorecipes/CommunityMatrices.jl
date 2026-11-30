# Empirical Dynamic Modeling (EDM): Takens delay-coordinate embedding, Simplex projection,
# S-map state-dependent nonlinearity test, and Convergent Cross Mapping (CCM)
# (Sugihara & May 1990; Sugihara 1994; Sugihara et al. 2012, Science 338:496–500).

"""
    delay_embedding(x::AbstractVector, E::Integer; tau::Integer = 1) -> Matrix{Float64}

Construct the Takens delay-coordinate embedding matrix of dimension `E` and time lag `tau`
from a scalar time series `x`. Row `k` (corresponding to time index `t = (E - 1) * tau + k`)
holds the backward-lagged state vector

```math
v(t) = [x_t,\\; x_{t-\\tau},\\; \\dots,\\; x_{t - (E - 1)\\tau}].
```

The returned matrix has size `(length(x) - (E - 1) * tau, E)`.
"""
function delay_embedding(x::AbstractVector{<:Real}, E::Integer; tau::Integer=1)
    Ev = Int(E)
    tv = Int(tau)
    Ev >= 1 || throw(ArgumentError("embedding dimension E must be >= 1, got $Ev"))
    tv >= 1 || throw(ArgumentError("time lag tau must be >= 1, got $tv"))
    N = length(x)
    start_t = (Ev - 1) * tv + 1
    N >= start_t ||
        throw(ArgumentError("series of length $N is too short for E = $Ev, tau = $tv"))
    M = Matrix{Float64}(undef, N - start_t + 1, Ev)
    for j in 1:Ev
        lag = (j - 1) * tv
        for r in 1:(N - start_t + 1)
            t = start_t + r - 1
            M[r, j] = Float64(x[t - lag])
        end
    end
    return M
end

function _edm_metrics(obs::Vector{Float64}, pred::Vector{Float64})
    n = length(obs)
    if n < 2
        return (rho=NaN, mae=NaN, rmse=NaN, n_pred=n)
    end
    mae = mean(abs.(obs .- pred))
    rmse = sqrt(mean(abs2.(obs .- pred)))
    mo = mean(obs)
    mp = mean(pred)
    vo = sum(abs2, obs .- mo)
    vp = sum(abs2, pred .- mp)
    rho = (vo > 0.0 && vp > 0.0) ? sum((obs .- mo) .* (pred .- mp)) / sqrt(vo * vp) : NaN
    return (rho=rho, mae=mae, rmse=rmse, n_pred=n)
end

# Build full-index delay vector lookup M_full[t, :] for valid t >= t_min = (E - 1) * tau + 1.
function _build_embedding_lookup(x::Vector{Float64}, E::Int, tau::Int)
    N = length(x)
    t_min = (E - 1) * tau + 1
    M = Matrix{Float64}(undef, N, E)
    fill!(M, NaN)
    for t in t_min:N
        for j in 1:E
            M[t, j] = x[t - (j - 1) * tau]
        end
    end
    return M, t_min
end

# Core simplex projection predicting target `y[t + tp]` from embedding `M` of source series.
function _simplex_core(M::Matrix{Float64}, y::Vector{Float64}, lib_idx::Vector{Int},
                       pred_idx::Vector{Int}, E::Int, tp::Int, exclusion_radius::Int)
    k = E + 1
    length(lib_idx) >= k ||
        throw(ArgumentError("library has $(length(lib_idx)) valid points; need at least E + 1 = $k"))
    n_lib = length(lib_idx)
    n_pred = length(pred_idx)

    obs = Float64[]
    preds = Float64[]
    sizehint!(obs, n_pred)
    sizehint!(preds, n_pred)

    dists = Vector{Float64}(undef, n_lib)
    order = Vector{Int}(undef, n_lib)
    nn_idx = Vector{Int}(undef, k)
    nn_dist = Vector{Float64}(undef, k)
    w = Vector{Float64}(undef, k)
    min_w = 1e-6

    for pt in pred_idx
        target_t = pt + tp
        (1 <= target_t <= length(y)) || continue
        yt = y[target_t]
        isfinite(yt) || continue

        # Compute Euclidean distances to all eligible library vectors
        n_elig = 0
        for li in 1:n_lib
            lt = lib_idx[li]
            if abs(lt - pt) <= exclusion_radius
                continue
            end
            lt_tgt = lt + tp
            (1 <= lt_tgt <= length(y)) || continue
            isfinite(y[lt_tgt]) || continue
            s = 0.0
            for j in 1:E
                d = M[lt, j] - M[pt, j]
                s += d * d
            end
            n_elig += 1
            dists[n_elig] = sqrt(s)
            order[n_elig] = lt
        end
        n_elig >= k || continue

        # Select k = E + 1 nearest neighbors via partial selection
        for r in 1:k
            best_i = r
            best_d = dists[r]
            for j in (r + 1):n_elig
                if dists[j] < best_d
                    best_d = dists[j]
                    best_i = j
                end
            end
            if best_i != r
                dists[r], dists[best_i] = dists[best_i], dists[r]
                order[r], order[best_i] = order[best_i], order[r]
            end
            nn_idx[r] = order[r]
            nn_dist[r] = dists[r]
        end

        d1 = nn_dist[1]
        wsum = 0.0
        if d1 == 0.0
            for r in 1:k
                wr = nn_dist[r] == 0.0 ? 1.0 : min_w
                w[r] = wr
                wsum += wr
            end
        else
            for r in 1:k
                wr = max(exp(-nn_dist[r] / d1), min_w)
                w[r] = wr
                wsum += wr
            end
        end

        yhat = 0.0
        for r in 1:k
            yhat += (w[r] / wsum) * y[nn_idx[r] + tp]
        end
        push!(obs, yt)
        push!(preds, yhat)
    end

    met = _edm_metrics(obs, preds)
    return (obs=obs, predictions=preds, rho=met.rho, mae=met.mae,
            rmse=met.rmse, n_pred=met.n_pred)
end

function _resolve_lib_pred(N::Int, t_min::Int, tp::Int, lib, pred)
    if lib === nothing && pred === nothing
        lo = max(t_min, 1 - tp)
        hi = min(N, N - tp)
        idx = collect(lo:hi)
        return idx, idx, true
    end
    lib_raw = lib === nothing ? collect(1:N) : collect(Int, lib)
    pred_raw = pred === nothing ? collect(1:N) : collect(Int, pred)
    lib_max = maximum(lib_raw)
    lib_min = minimum(lib_raw)
    lib_idx = [t
               for t in lib_raw
               if t >= t_min && 1 <= t + tp <= N &&
                      (lib === nothing || (lib_min <= t + tp <= lib_max))]
    pred_max = maximum(pred_raw)
    pred_min = minimum(pred_raw)
    pred_idx = [t
                for t in pred_raw
                if t >= t_min && 1 <= t + tp <= N &&
                       (pred === nothing || (pred_min <= t + tp <= pred_max))]
    return lib_idx, pred_idx, false
end

"""
    simplex_projection(x::AbstractVector; E = 1:8, tau = 1, tp = 1, lib = nothing,
                       pred = nothing, exclusion_radius = 0)

Sugihara & May (1990) **Simplex projection** forecast skill across embedding dimension(s) `E`
using `E + 1` nearest neighbours in delay-coordinate space with exponential distance weights.

- When `lib === nothing` and `pred === nothing`, performs leave-one-out cross-validation over
  the full series (excluding points within `exclusion_radius` of the target; `0` excludes the
  target itself).
- When `lib` and `pred` are provided (e.g. `lib = 1:100, pred = 101:200`), uses `lib` as the
  attractor library and forecasts `pred` `tp` steps ahead (matching `rEDM::Simplex`).

When `E` is a collection (default `1:8`), returns `(E, rho, mae, rmse, E_opt, best_rho)`.
When `E` is a single integer, returns `(E, rho, mae, rmse, observations, predictions)`.
"""
function simplex_projection(x::AbstractVector{<:Real}; E=1:8, tau::Integer=1,
                            tp::Integer=1, lib=nothing, pred=nothing,
                            exclusion_radius::Integer=0)
    xv = collect(Float64, x)
    N = length(xv)
    tv = Int(tau)
    tpv = Int(tp)
    exr = Int(exclusion_radius)
    tv >= 1 || throw(ArgumentError("tau must be >= 1, got $tv"))
    exr >= 0 || throw(ArgumentError("exclusion_radius must be >= 0, got $exr"))

    if E isa Integer
        Ev = Int(E)
        M, t_min = _build_embedding_lookup(xv, Ev, tv)
        lib_idx, pred_idx, _ = _resolve_lib_pred(N, t_min, tpv, lib, pred)
        res = _simplex_core(M, xv, lib_idx, pred_idx, Ev, tpv, exr)
        return (E=Ev, rho=res.rho, mae=res.mae, rmse=res.rmse,
                observations=res.obs, predictions=res.predictions)
    end

    Es = collect(Int, E)
    isempty(Es) && throw(ArgumentError("E must be non-empty"))
    rhos = Vector{Float64}(undef, length(Es))
    maes = Vector{Float64}(undef, length(Es))
    rmses = Vector{Float64}(undef, length(Es))
    for (i, Ev) in enumerate(Es)
        M, t_min = _build_embedding_lookup(xv, Ev, tv)
        lib_idx, pred_idx, _ = _resolve_lib_pred(N, t_min, tpv, lib, pred)
        res = _simplex_core(M, xv, lib_idx, pred_idx, Ev, tpv, exr)
        rhos[i] = res.rho
        maes[i] = res.mae
        rmses[i] = res.rmse
    end
    valid = findall(isfinite, rhos)
    best_i = isempty(valid) ? 1 : valid[argmax(rhos[valid])]
    return (E=Es, rho=rhos, mae=maes, rmse=rmses,
            E_opt=Es[best_i], best_rho=rhos[best_i])
end

# S-map SVD locally weighted linear solver (Sugihara 1994; rEDM::SMap).
function _smap_predict_series(M::Matrix{Float64}, y::Vector{Float64}, lib_idx::Vector{Int},
                              pred_idx::Vector{Int}, E::Int, tp::Int, theta::Float64,
                              exclusion_radius::Int)
    n_lib = length(lib_idx)
    obs = Float64[]
    preds = Float64[]
    sizehint!(obs, length(pred_idx))
    sizehint!(preds, length(pred_idx))

    dists = Vector{Float64}(undef, n_lib)
    elig = Vector{Int}(undef, n_lib)

    for pt in pred_idx
        target_t = pt + tp
        (1 <= target_t <= length(y)) || continue
        yt = y[target_t]
        isfinite(yt) || continue

        n_elig = 0
        dsum = 0.0
        for li in 1:n_lib
            lt = lib_idx[li]
            abs(lt - pt) <= exclusion_radius && continue
            lt_tgt = lt + tp
            (1 <= lt_tgt <= length(y)) || continue
            isfinite(y[lt_tgt]) || continue
            s = 0.0
            for j in 1:E
                d = M[lt, j] - M[pt, j]
                s += d * d
            end
            dist = sqrt(s)
            n_elig += 1
            dists[n_elig] = dist
            elig[n_elig] = lt
            dsum += dist
        end
        n_elig >= E + 2 || continue

        dbar = dsum / n_elig
        A = Matrix{Float64}(undef, n_elig, E + 1)
        b = Vector{Float64}(undef, n_elig)
        for r in 1:n_elig
            lt = elig[r]
            w = (theta == 0.0 || dbar == 0.0) ? 1.0 : exp(-theta * dists[r] / dbar)
            A[r, 1] = w
            for j in 1:E
                A[r, j + 1] = w * M[lt, j]
            end
            b[r] = w * y[lt + tp]
        end

        # SVD least squares matching rEDM::SMap singular-value truncation (1e-5 * s_max)
        F = svd(A)
        s_thresh = 1e-5 * (isempty(F.S) ? 0.0 : F.S[1])
        utb = F.U' * b
        c = zeros(Float64, E + 1)
        for j in eachindex(F.S)
            if F.S[j] > s_thresh
                c .+= (utb[j] / F.S[j]) .* view(F.V, :, j)
            end
        end

        yhat = c[1]
        for j in 1:E
            yhat += c[j + 1] * M[pt, j]
        end
        push!(obs, yt)
        push!(preds, yhat)
    end

    met = _edm_metrics(obs, preds)
    return (obs=obs, predictions=preds, rho=met.rho, mae=met.mae,
            rmse=met.rmse, n_pred=met.n_pred)
end

"""
    smap_nonlinearity(x::AbstractVector; E, tau = 1, tp = 1,
                      thetas = [0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0],
                      lib = nothing, pred = nothing, exclusion_radius = 0)
        -> (thetas, rho, mae, rmse, theta_opt, rho_linear, rho_max, delta_rho, nonlinear)

Sugihara (1994) **S-map test for state-dependent nonlinearity**. Fits locally weighted linear
maps with localisation parameter `θ ∈ thetas` (`θ = 0` is a global linear AR(`E`) model;
`θ > 0` weights nearby attractor states exponentially by ``\\exp(-\\theta d / \\bar{d})``).

A strictly positive improvement `delta_rho = max_θ ρ(θ) - ρ(0)` (`nonlinear == true`) is the
signature of nonlinear state-dependent dynamics rather than linear stochastic dynamics.
"""
function smap_nonlinearity(x::AbstractVector{<:Real}; E::Integer, tau::Integer=1,
                           tp::Integer=1,
                           thetas::AbstractVector{<:Real}=[0.0, 0.1, 0.5, 1.0, 2.0, 4.0,
                                                           8.0],
                           lib=nothing, pred=nothing, exclusion_radius::Integer=0)
    xv = collect(Float64, x)
    Ev = Int(E)
    tv = Int(tau)
    tpv = Int(tp)
    exr = Int(exclusion_radius)
    Ev >= 1 || throw(ArgumentError("E must be >= 1, got $Ev"))
    tv >= 1 || throw(ArgumentError("tau must be >= 1, got $tv"))
    isempty(thetas) && throw(ArgumentError("thetas must be non-empty"))
    th = collect(Float64, thetas)
    all(>=(0.0), th) || throw(ArgumentError("all thetas must be nonnegative"))

    M, t_min = _build_embedding_lookup(xv, Ev, tv)
    lib_idx, pred_idx, _ = _resolve_lib_pred(length(xv), t_min, tpv, lib, pred)

    m = length(th)
    rhos = Vector{Float64}(undef, m)
    maes = Vector{Float64}(undef, m)
    rmses = Vector{Float64}(undef, m)
    for i in 1:m
        res = _smap_predict_series(M, xv, lib_idx, pred_idx, Ev, tpv, th[i], exr)
        rhos[i] = res.rho
        maes[i] = res.mae
        rmses[i] = res.rmse
    end

    idx0 = findfirst(==(0.0), th)
    rho_lin = idx0 === nothing ?
              _smap_predict_series(M, xv, lib_idx, pred_idx, Ev, tpv, 0.0, exr).rho :
              rhos[idx0]
    valid = findall(isfinite, rhos)
    best_i = isempty(valid) ? 1 : valid[argmax(rhos[valid])]
    rho_max = rhos[best_i]
    delta_rho = rho_max - rho_lin

    return (thetas=th, rho=rhos, mae=maes, rmse=rmses,
            theta_opt=th[best_i], rho_linear=rho_lin, rho_max=rho_max,
            delta_rho=delta_rho,
            nonlinear=isfinite(delta_rho) && delta_rho > 0.0 && th[best_i] > 0.0)
end

# Sample `L` indices from `pool` (without replacement when L <= length(pool)).
function _sample_library_indices(rng::AbstractRNG, pool::Vector{Int}, L::Int)
    n = length(pool)
    L >= n && return copy(pool)
    idx = copy(pool)
    # Partial Fisher–Yates shuffle for first L elements
    for i in 1:L
        j = rand(rng, i:n)
        idx[i], idx[j] = idx[j], idx[i]
    end
    return idx[1:L]
end

"""
    convergent_cross_mapping(x::AbstractVector, y::AbstractVector; E, tau = 1, tp = 0,
                             lib_sizes = nothing, n_samples = 25,
                             rng = Random.Xoshiro(1), exclusion_radius = 0,
                             n_surrogates = 0)
        -> (lib_sizes, rho_x_causes_y, rho_y_causes_x, se_x_causes_y, se_y_causes_x,
            converged_x_causes_y, converged_y_causes_x, p_x_causes_y, p_y_causes_x)

Sugihara et al. (2012, *Science* 338:496–500) **Convergent Cross Mapping (CCM)** test for
nonlinear dynamical causality between time series `x` and `y`.

In Takens' theorem, if variable `x` causally forces `y` (``x \\to y``), then information
about `x` is encoded in the shadow manifold ``M_y`` reconstructed from `y`. Consequently:

- `rho_x_causes_y`: cross-map skill ``\\rho(L)`` of reconstructing `x` from ``M_y`` (denoted
  `y:x` in `rEDM::CCM`); convergence with library size `L` indicates **`x` causes `y`**;
- `rho_y_causes_x`: cross-map skill ``\\rho(L)`` of reconstructing `y` from ``M_x`` (denoted
  `x:y` in `rEDM::CCM`); convergence with library size `L` indicates **`y` causes `x`**.

`converged_*` checks that terminal cross-map skill is positive and rises meaningfully from
`lib_sizes[1]` to `lib_sizes[end]`. When `n_surrogates > 0`, circular time-shift surrogates
provide one-sided nonparametric p-values `p_x_causes_y` and `p_y_causes_x` (`NaN` when
`n_surrogates == 0`).
"""
function convergent_cross_mapping(x::AbstractVector{<:Real}, y::AbstractVector{<:Real};
                                  E::Integer, tau::Integer=1, tp::Integer=0,
                                  lib_sizes=nothing, n_samples::Integer=25,
                                  rng::AbstractRNG=Random.Xoshiro(1),
                                  exclusion_radius::Integer=0,
                                  n_surrogates::Integer=0)
    xv = collect(Float64, x)
    yv = collect(Float64, y)
    N = length(xv)
    length(yv) == N || throw(DimensionMismatch("x and y must have the same length"))
    Ev = Int(E)
    tv = Int(tau)
    tpv = Int(tp)
    exr = Int(exclusion_radius)
    nsamp = Int(n_samples)
    nsur = Int(n_surrogates)
    Ev >= 1 || throw(ArgumentError("E must be >= 1, got $Ev"))
    tv >= 1 || throw(ArgumentError("tau must be >= 1, got $tv"))
    nsamp >= 1 || throw(ArgumentError("n_samples must be >= 1, got $nsamp"))
    nsur >= 0 || throw(ArgumentError("n_surrogates must be >= 0, got $nsur"))

    Mx, t_min = _build_embedding_lookup(xv, Ev, tv)
    My, _ = _build_embedding_lookup(yv, Ev, tv)

    lo = max(t_min, 1 - tpv)
    hi = min(N, N - tpv)
    pool = collect(lo:hi)
    n_valid = length(pool)
    n_valid >= Ev + 2 ||
        throw(ArgumentError("too few valid embedded points ($n_valid) for E = $Ev"))

    Ls = if lib_sizes === nothing
        L_min = max(Ev + 2, min(15, n_valid ÷ 4))
        L_max = n_valid
        unique(round.(Int, range(L_min, L_max; length=min(6, max(2, L_max - L_min + 1)))))
    else
        v = collect(Int, lib_sizes)
        isempty(v) && throw(ArgumentError("lib_sizes must be non-empty"))
        all(L -> Ev + 1 <= L <= n_valid, v) ||
            throw(ArgumentError("each lib_size must lie in [$(Ev + 1), $n_valid]"))
        v
    end

    mL = length(Ls)
    rho_xy = Vector{Float64}(undef, mL)  # x causes y: M_y -> x
    rho_yx = Vector{Float64}(undef, mL)  # y causes x: M_x -> y
    se_xy = Vector{Float64}(undef, mL)
    se_yx = Vector{Float64}(undef, mL)

    for (k, L) in enumerate(Ls)
        n_rep = L == n_valid ? 1 : nsamp
        r1 = Vector{Float64}(undef, n_rep)
        r2 = Vector{Float64}(undef, n_rep)
        for s in 1:n_rep
            lib_s = _sample_library_indices(rng, pool, L)
            r1[s] = _simplex_core(My, xv, lib_s, pool, Ev, tpv, exr).rho
            r2[s] = _simplex_core(Mx, yv, lib_s, pool, Ev, tpv, exr).rho
        end
        rho_xy[k] = mean(r1)
        rho_yx[k] = mean(r2)
        se_xy[k] = n_rep > 1 ? std(r1) / sqrt(n_rep) : 0.0
        se_yx[k] = n_rep > 1 ? std(r2) / sqrt(n_rep) : 0.0
    end

    conv_xy = mL >= 2 && isfinite(rho_xy[1]) && isfinite(rho_xy[end]) &&
              rho_xy[end] > 0.1 && (rho_xy[end] - rho_xy[1] > 0.05)
    conv_yx = mL >= 2 && isfinite(rho_yx[1]) && isfinite(rho_yx[end]) &&
              rho_yx[end] > 0.1 && (rho_yx[end] - rho_yx[1] > 0.05)

    p_xy = NaN
    p_yx = NaN
    if nsur > 0
        L_max = Ls[end]
        lib_full = L_max == n_valid ? pool : _sample_library_indices(rng, pool, L_max)
        obs_xy = rho_xy[end]
        obs_yx = rho_yx[end]
        ge_xy = 0
        ge_yx = 0
        min_shift = max(2, Ev * tv)
        max_shift = max(min_shift, N - min_shift)
        for _ in 1:nsur
            sh1 = rand(rng, min_shift:max_shift)
            x_sur = circshift(xv, sh1)
            r_sur_xy = _simplex_core(My, x_sur, lib_full, pool, Ev, tpv, exr).rho
            isfinite(r_sur_xy) && r_sur_xy >= obs_xy && (ge_xy += 1)

            sh2 = rand(rng, min_shift:max_shift)
            y_sur = circshift(yv, sh2)
            r_sur_yx = _simplex_core(Mx, y_sur, lib_full, pool, Ev, tpv, exr).rho
            isfinite(r_sur_yx) && r_sur_yx >= obs_yx && (ge_yx += 1)
        end
        p_xy = (1 + ge_xy) / (1 + nsur)
        p_yx = (1 + ge_yx) / (1 + nsur)
    end

    return (lib_sizes=Ls, rho_x_causes_y=rho_xy, rho_y_causes_x=rho_yx,
            se_x_causes_y=se_xy, se_y_causes_x=se_yx,
            converged_x_causes_y=conv_xy, converged_y_causes_x=conv_yx,
            p_x_causes_y=p_xy, p_y_causes_x=p_yx)
end
