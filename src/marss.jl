# Multivariate Autoregressive State-Space (MARSS) models via exact Kalman filtering,
# Rauch–Tung–Striebel smoothing, lag-1 covariance smoothing, and Holmes (2012) EM updates
# with exact missing-data projection (Holmes, Ward & Wills 2012, The R Journal 4:11–19).

const _VALID_MARSS_B = (:unconstrained, :diagonal, :identity)
const _VALID_MARSS_Q = (:diagonal, :unconstrained, :equalvarcov)
const _VALID_MARSS_R = (:diagonal, :equalvarcov, :zero, :unconstrained)
const _VALID_MARSS_U = (:unequal, :equal, :zero)
const _VALID_MARSS_A = (:zero, :scaling, :unequal)

"""
    MARSSSpec(; B = :unconstrained, Q = :diagonal, R = :diagonal, U = :unequal,
              A = :zero, Z = nothing, V0 = nothing)

Structural specification for a discrete-time Multivariate Autoregressive State-Space (MARSS)
model (Holmes, Ward & Wills 2012):

```math
x_t = B x_{t-1} + u + w_t, \\quad w_t \\sim \\mathcal{N}(0, Q), \\qquad
y_t = Z x_t + a + v_t, \\quad v_t \\sim \\mathcal{N}(0, R),
```

with initial state ``x_0 \\sim \\mathcal{N}(\\pi, V_0)`` (default `V0 = nothing` sets
``V_0 = 0`` and estimates fixed ``x_0 = \\pi``, matching R `MARSS` `tinitx = 0, V0 = "zero"`).

Constraint keywords:
- `B`: `:unconstrained` (full interaction matrix), `:diagonal` (no interspecific effects),
  or `:identity` (random walk);
- `Q`: `:diagonal` (diagonal and unequal process variances), `:unconstrained`, or `:equalvarcov`;
- `R`: `:diagonal` (diagonal and unequal observation variances), `:equalvarcov`, `:zero`
  (no observation error), or `:unconstrained`;
- `U`: `:unequal` (species-specific drift), `:equal` (shared drift), or `:zero`;
- `A`: `:zero`, `:scaling` (first observation per latent state fixed to `0`, remaining free),
  or `:unequal`;
- `Z`: `nothing` or `I` for identity observation mapping (`m = n`), or an `n × m` design
  matrix mapping `m` latent states to `n` observed series;
- `V0`: `nothing` for zero initial covariance (MARSS default), or an `m × m` positive
  semidefinite matrix.
"""
struct MARSSSpec
    B::Symbol
    Q::Symbol
    R::Symbol
    U::Symbol
    A::Symbol
    Z::Union{Nothing, Matrix{Float64}}
    V0::Union{Nothing, Matrix{Float64}}
    function MARSSSpec(;
            B::Symbol = :unconstrained, Q::Symbol = :diagonal,
            R::Symbol = :diagonal, U::Symbol = :unequal, A::Symbol = :zero,
            Z = nothing, V0 = nothing
        )
        B in _VALID_MARSS_B ||
            throw(ArgumentError("B must be one of $_VALID_MARSS_B, got :$B"))
        Q in _VALID_MARSS_Q ||
            throw(ArgumentError("Q must be one of $_VALID_MARSS_Q, got :$Q"))
        R in _VALID_MARSS_R ||
            throw(ArgumentError("R must be one of $_VALID_MARSS_R, got :$R"))
        U in _VALID_MARSS_U ||
            throw(ArgumentError("U must be one of $_VALID_MARSS_U, got :$U"))
        A in _VALID_MARSS_A ||
            throw(ArgumentError("A must be one of $_VALID_MARSS_A, got :$A"))
        Zmat = if Z === nothing || Z isa UniformScaling
            nothing
        else
            Matrix{Float64}(Z)
        end
        V0mat = if V0 === nothing
            nothing
        else
            M = Matrix{Float64}(V0)
            size(M, 1) == size(M, 2) || throw(ArgumentError("V0 must be square"))
            M
        end
        return new(B, Q, R, U, A, Zmat, V0mat)
    end
end

"""
    MARSSFit

Result of fitting a [`MARSSSpec`](@ref) via [`fit_marss`](@ref).

Fields:
- `spec`: the [`MARSSSpec`](@ref) used for estimation;
- `states`: `T × m` matrix of RTS-smoothed latent states ``x_{t\\mid T}``;
- `state_vcov`: length-`T` vector of `m × m` smoothed state covariances ``V_{t\\mid T}``;
- `B`, `U`, `Q`, `R`, `A`, `Z`, `x0`, `V0`: maximum-likelihood parameter estimates;
- `loglik`, `aic`, `aicc`: exact Kalman-filter innovation log-likelihood and information
  criteria (`n_params` free parameters, `n_obs` non-missing scalar observations);
- `converged`, `iterations`: EM convergence flag and iteration count.

Convert to a typed discrete-time community Jacobian with [`marss_jacobian`](@ref) to apply
all `ResilienceCore` metrics (`resilience`, `reactivity`, `stochastic_invariability`,
`press_sensitivity`, `jacobian_profile`).
"""
struct MARSSFit
    spec::MARSSSpec
    states::Matrix{Float64}
    state_vcov::Vector{Matrix{Float64}}
    B::Matrix{Float64}
    U::Vector{Float64}
    Q::Matrix{Float64}
    R::Matrix{Float64}
    A::Vector{Float64}
    Z::Matrix{Float64}
    x0::Vector{Float64}
    V0::Matrix{Float64}
    loglik::Float64
    aic::Float64
    aicc::Float64
    n_params::Int
    n_obs::Int
    converged::Bool
    iterations::Int
end

# Extract observed indices and values at each time step (treating missing and NaN as missing).
function _parse_marss_observations(Y::AbstractMatrix)
    T, n = size(Y)
    T >= 3 || throw(ArgumentError("MARSS requires at least 3 time steps, got $T"))
    n >= 1 || throw(ArgumentError("MARSS requires at least 1 observed series, got $n"))
    obs_idx = Vector{Vector{Int}}(undef, T)
    mis_idx = Vector{Vector{Int}}(undef, T)
    obs_val = Vector{Vector{Float64}}(undef, T)
    n_obs = 0
    for t in 1:T
        oi = Int[]
        mi = Int[]
        ov = Float64[]
        for i in 1:n
            v = Y[t, i]
            if ismissing(v) || (v isa AbstractFloat && isnan(v))
                push!(mi, i)
            else
                push!(oi, i)
                push!(ov, Float64(v))
                n_obs += 1
            end
        end
        obs_idx[t] = oi
        mis_idx[t] = mi
        obs_val[t] = ov
    end
    n_obs >= n + 1 || throw(ArgumentError("too few non-missing observations ($n_obs)"))
    return obs_idx, mis_idx, obs_val, n_obs
end

# Linearly interpolate missing values per column purely to form initial EM guesses.
function _interp_init_matrix(Y::AbstractMatrix)
    T, n = size(Y)
    X = Matrix{Float64}(undef, T, n)
    for j in 1:n
        good = Int[]
        vals = Float64[]
        for t in 1:T
            v = Y[t, j]
            if !ismissing(v) && !(v isa AbstractFloat && isnan(v))
                push!(good, t)
                push!(vals, Float64(v))
            end
        end
        isempty(good) &&
            throw(ArgumentError("column $j of Y has no non-missing observations"))
        for t in 1:T
            if t <= good[1]
                X[t, j] = vals[1]
            elseif t >= good[end]
                X[t, j] = vals[end]
            else
                k = searchsortedlast(good, t)
                if good[k] == t
                    X[t, j] = vals[k]
                else
                    w = (t - good[k]) / (good[k + 1] - good[k])
                    X[t, j] = (1.0 - w) * vals[k] + w * vals[k + 1]
                end
            end
        end
    end
    return X
end

function _free_a_indices(A_mode::Symbol, Z::Matrix{Float64})
    n, m = size(Z)
    if A_mode === :zero
        return Int[]
    elseif A_mode === :unequal
        return collect(1:n)
    elseif A_mode === :scaling
        fixed = falses(n)
        for j in 1:m
            for i in 1:n
                if abs(Z[i, j]) > 1.0e-12
                    fixed[i] = true
                    break
                end
            end
        end
        return [i for i in 1:n if !fixed[i]]
    end
    return Int[]
end

function _count_marss_params(spec::MARSSSpec, n::Int, m::Int, free_a::Vector{Int})
    kb = spec.B === :unconstrained ? m * m : (spec.B === :diagonal ? m : 0)
    ku = spec.U === :unequal ? m : (spec.U === :equal ? 1 : 0)
    kq = if spec.Q === :unconstrained
        (m * (m + 1)) ÷ 2
    elseif spec.Q === :diagonal
        m
    else
        m > 1 ? 2 : 1
    end
    kr = if spec.R === :zero
        0
    elseif spec.R === :unconstrained
        (n * (n + 1)) ÷ 2
    elseif spec.R === :diagonal
        n
    else
        n > 1 ? 2 : 1
    end
    ka = length(free_a)
    kx0 = m
    return kb + ku + kq + kr + ka + kx0
end

# Symmetrise and gently project a covariance matrix to positive definiteness.
function _ensure_psd(M::Matrix{Float64}; floor::Float64 = 1.0e-10)
    S = 0.5 .* (M .+ M')
    ev = eigen(Symmetric(S))
    vals = max.(ev.values, floor)
    out = ev.vectors * Diagonal(vals) * ev.vectors'
    return 0.5 .* (out .+ out')
end

# Exact Kalman filter + RTS smoother + lag-1 covariance smoother (Holmes 2012).
function _kalman_filter_smoother(
        obs_idx::Vector{Vector{Int}},
        obs_val::Vector{Vector{Float64}},
        B::Matrix{Float64}, u::Vector{Float64}, Q::Matrix{Float64},
        Z::Matrix{Float64}, a::Vector{Float64}, R::Matrix{Float64},
        x0::Vector{Float64}, V0::Matrix{Float64}
    )
    T = length(obs_idx)
    m = length(x0)
    Im = Matrix{Float64}(I, m, m)

    # Index 1 corresponds to t = 0; index t + 1 corresponds to time step t = 1..T.
    x_filt = Vector{Vector{Float64}}(undef, T + 1)
    V_filt = Vector{Matrix{Float64}}(undef, T + 1)
    x_pred = Vector{Vector{Float64}}(undef, T)
    V_pred = Vector{Matrix{Float64}}(undef, T)
    K_last = zeros(Float64, m, 0)
    Z_last = zeros(Float64, 0, m)

    x_filt[1] = copy(x0)
    V_filt[1] = copy(V0)

    loglik = 0.0
    log2pi = log(2.0 * Float64(pi))

    for t in 1:T
        xp = B * x_filt[t] .+ u
        Vp = B * V_filt[t] * B' .+ Q
        Vp = 0.5 .* (Vp .+ Vp')
        x_pred[t] = xp
        V_pred[t] = Vp

        oi = obs_idx[t]
        nt = length(oi)
        if nt == 0
            x_filt[t + 1] = copy(xp)
            V_filt[t + 1] = copy(Vp)
            if t == T
                K_last = zeros(Float64, m, 0)
                Z_last = zeros(Float64, 0, m)
            end
            continue
        end

        Zt = Z[oi, :]
        at = a[oi]
        Rt = R[oi, oi]
        yt = obs_val[t]

        ν = yt .- (Zt * xp .+ at)
        Σ = Zt * Vp * Zt' .+ Rt
        Σ = 0.5 .* (Σ .+ Σ')

        FΣ = cholesky(Symmetric(Σ); check = false)
        if !issuccess(FΣ)
            Σ = _ensure_psd(Σ; floor = 1.0e-11)
            FΣ = cholesky(Symmetric(Σ))
        end

        ld = 2.0 * sum(log, diag(FΣ.U))
        quad = dot(ν, FΣ \ ν)
        loglik += -0.5 * (nt * log2pi + ld + quad)

        # Kalman gain K_t = V_p Z_t' Σ^{-1}
        Kt = (Vp * Zt') / FΣ
        xf = xp .+ Kt * ν
        # Joseph stabilized covariance update preserves symmetry & PSD
        IKZ = Im .- Kt * Zt
        Vf = IKZ * Vp * IKZ' .+ Kt * Rt * Kt'
        Vf = 0.5 .* (Vf .+ Vf')

        x_filt[t + 1] = xf
        V_filt[t + 1] = Vf
        if t == T
            K_last = Kt
            Z_last = Zt
        end
    end

    # Rauch–Tung–Striebel smoother: t = T down to 0 (stored at index t + 1)
    x_sm = Vector{Vector{Float64}}(undef, T + 1)
    V_sm = Vector{Matrix{Float64}}(undef, T + 1)
    J_gain = Vector{Matrix{Float64}}(undef, T)

    x_sm[T + 1] = copy(x_filt[T + 1])
    V_sm[T + 1] = copy(V_filt[T + 1])

    for t in (T - 1):-1:0
        Vp_next = V_pred[t + 1]
        Jt = if norm(V_filt[t + 1], Inf) == 0.0
            zeros(Float64, m, m)
        else
            FV = cholesky(Symmetric(Vp_next); check = false)
            if issuccess(FV)
                (V_filt[t + 1] * B') / FV
            else
                (V_filt[t + 1] * B') * pinv(Vp_next)
            end
        end
        J_gain[t + 1] = Jt
        x_sm[t + 1] = x_filt[t + 1] .+ Jt * (x_sm[t + 2] .- x_pred[t + 1])
        Vs = V_filt[t + 1] .+ Jt * (V_sm[t + 2] .- Vp_next) * Jt'
        V_sm[t + 1] = 0.5 .* (Vs .+ Vs')
    end

    # Lag-1 covariance smoother V_{t, t-1 | T} for t = 1..T (Holmes 2012 Eq. 6)
    V_lag1 = Vector{Matrix{Float64}}(undef, T)
    IKZT = size(K_last, 2) == 0 ? Im : (Im .- K_last * Z_last)
    V_lag1[T] = IKZT * B * V_filt[T]
    for t in (T - 1):-1:1
        Jt = J_gain[t + 1]
        Jtm1 = J_gain[t]
        V_lag1[t] = V_filt[t + 1] * Jtm1' .+
            Jt * (V_lag1[t + 1] .- B * V_filt[t + 1]) * Jtm1'
    end

    return (loglik = loglik, x_sm = x_sm, V_sm = V_sm, V_lag1 = V_lag1)
end

# Project covariance matrix according to MARSS Q / R constraint.
function _project_cov_constraint(W::Matrix{Float64}, mode::Symbol; floor::Float64 = 1.0e-9)
    d = size(W, 1)
    Ws = 0.5 .* (W .+ W')
    if mode === :zero
        return zeros(Float64, d, d)
    elseif mode === :diagonal
        return Matrix(Diagonal([max(Ws[i, i], floor) for i in 1:d]))
    elseif mode === :equalvarcov
        diag_mean = max(sum(Ws[i, i] for i in 1:d) / d, floor)
        if d == 1
            return fill(diag_mean, 1, 1)
        end
        off_sum = sum(Ws) - sum(Ws[i, i] for i in 1:d)
        c = off_sum / (d * (d - 1))
        # Ensure strict positive definiteness: -d_val/(d-1) < c < d_val
        c_lo = -diag_mean / (d - 1) + 1.0e-6 * diag_mean
        c_hi = diag_mean - 1.0e-6 * diag_mean
        c = clamp(c, c_lo, c_hi)
        M = fill(c, d, d)
        for i in 1:d
            M[i, i] = diag_mean
        end
        return M
    elseif mode === :unconstrained
        return _ensure_psd(Ws; floor = floor)
    end
    return throw(ArgumentError("unsupported covariance constraint :$mode"))
end

"""
    fit_marss(Y::AbstractMatrix; B = :unconstrained, Q = :diagonal, R = :diagonal,
              U = :unequal, A = :zero, Z = I, V0 = nothing, max_iter = 500, tol = 1e-6)
        -> MARSSFit
    fit_marss(Y::AbstractMatrix, spec::MARSSSpec; max_iter = 500, tol = 1e-6)
        -> MARSSFit

Fit a Multivariate Autoregressive State-Space (MARSS) model to a `T × n` observation matrix
`Y` (rows are time steps, columns are observed species / series; entries may be `missing` or
`NaN`) using exact Kalman filtering, Rauch–Tung–Striebel smoothing, lag-1 covariance
smoothing, and the Holmes (2012) Expectation–Maximisation (EM) algorithm.

Model equations:
- State process: ``x_t = B x_{t-1} + u + w_t,\\; w_t \\sim \\mathcal{N}(0, Q)``
- Observation model: ``y_t = Z x_t + a + v_t,\\; v_t \\sim \\mathcal{N}(0, R)``

Missing entries at time `t` are handled via exact row projection in the Kalman update and
exact conditional-expectation sufficient statistics in the M-step for `A` and `R`.
"""
function fit_marss(
        Y::AbstractMatrix, spec::MARSSSpec; max_iter::Integer = 500,
        tol::Real = 1.0e-6
    )
    max_it = Int(max_iter)
    max_it >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_it"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))

    T, n = size(Y)
    obs_idx, mis_idx, obs_val, n_obs = _parse_marss_observations(Y)

    Z = spec.Z === nothing ? Matrix{Float64}(I, n, n) : copy(spec.Z)
    size(Z, 1) == n ||
        throw(DimensionMismatch("Z has $(size(Z, 1)) rows for $n observed series"))
    m = size(Z, 2)

    V0 = spec.V0 === nothing ? zeros(Float64, m, m) : copy(spec.V0)
    size(V0) == (m, m) || throw(DimensionMismatch("V0 must have size ($m, $m)"))
    fixed_x0 = norm(V0, Inf) == 0.0

    free_a = _free_a_indices(spec.A, Z)

    # Construct sensible initial parameter guesses from linearly interpolated observations.
    Y_interp = _interp_init_matrix(Y)
    X_init = Y_interp * pinv(Z)'  # T × m
    X0_reg = X_init[1:(T - 1), :]
    X1_reg = X_init[2:T, :]
    D_reg = hcat(ones(Float64, T - 1), X0_reg)
    β_init = pinv(D_reg) * X1_reg  # (1 + m) × m
    B_ols = Matrix(β_init[2:end, :]')
    u_ols = vec(β_init[1, :])

    B = if spec.B === :identity
        Matrix{Float64}(I, m, m)
    elseif spec.B === :diagonal
        Matrix(Diagonal([clamp(B_ols[i, i], -0.95, 0.95) for i in 1:m]))
    else
        ev = eigvals(B_ols)
        ρ = isempty(ev) ? 0.0 : maximum(abs, ev)
        ρ >= 0.98 ? (0.95 / ρ) .* B_ols : B_ols
    end

    u = if spec.U === :zero
        zeros(Float64, m)
    elseif spec.U === :equal
        fill(mean(u_ols), m)
    else
        copy(u_ols)
    end

    res_init = X1_reg .- (X0_reg * B' .+ u')
    cov_res = (res_init' * res_init) ./ max(T - 1, 1)
    Q = _project_cov_constraint(
        0.7 .* cov_res .+ 1.0e-2 .* Matrix{Float64}(I, m, m), spec.Q;
        floor = 1.0e-4
    )

    a = zeros(Float64, n)
    if !isempty(free_a)
        r_obs = Y_interp .- X_init * Z'
        for i in free_a
            a[i] = mean(view(r_obs, :, i))
        end
    end

    R = if spec.R === :zero
        zeros(Float64, n, n)
    else
        r_obs = Y_interp .- (X_init * Z' .+ a')
        cov_obs = (r_obs' * r_obs) ./ T
        _project_cov_constraint(
            0.3 .* cov_obs .+ 1.0e-2 .* Matrix{Float64}(I, n, n), spec.R;
            floor = 1.0e-4
        )
    end

    x0 = vec(X_init[1, :])
    prev_ll = -Inf
    converged = false
    iters = 0
    kf = _kalman_filter_smoother(obs_idx, obs_val, B, u, Q, Z, a, R, x0, V0)

    for iter in 1:max_it
        iters = iter
        x_sm = kf.x_sm
        V_sm = kf.V_sm
        V_lag1 = kf.V_lag1

        # Sufficient statistics for the state equation:
        # P_t = V_{t|T} + x_{t|T} x_{t|T}', P_{t, t-1} = V_{t,t-1|T} + x_{t|T} x_{t-1|T}'
        S11 = zeros(Float64, m, m)
        S00 = zeros(Float64, m, m)
        S10 = zeros(Float64, m, m)
        s1 = zeros(Float64, m)
        s0 = zeros(Float64, m)

        for t in 1:T
            xt = x_sm[t + 1]
            xtm1 = x_sm[t]
            Pt = V_sm[t + 1] .+ xt * xt'
            Ptm1 = V_sm[t] .+ xtm1 * xtm1'
            Pt_tm1 = V_lag1[t] .+ xt * xtm1'
            S11 .+= Pt
            S00 .+= Ptm1
            S10 .+= Pt_tm1
            s1 .+= xt
            s0 .+= xtm1
        end

        Qinv = try
            inv(cholesky(Symmetric(_ensure_psd(Q; floor = 1.0e-10))))
        catch
            pinv(Q)
        end

        # 1. M-step for B (holding u, Q)
        B_new = copy(B)
        if spec.B === :unconstrained
            rhs_B = S10 .- u * s0'
            B_new = try
                rhs_B / cholesky(Symmetric(_ensure_psd(S00; floor = 1.0e-12)))
            catch
                rhs_B * pinv(S00)
            end
        elseif spec.B === :diagonal
            # Exact Holmes (2012) diagonal B update: (S00 ⊙ Q⁻¹) b = diag(Q⁻¹ (S10 - u s0'))
            M_diag = S00 .* Qinv
            r_diag = diag(Qinv * (S10 .- u * s0'))
            b_vec = try
                M_diag \ r_diag
            catch
                pinv(M_diag) * r_diag
            end
            B_new = Matrix(Diagonal(b_vec))
        end

        # 2. M-step for U (holding updated B_new, Q)
        u_new = copy(u)
        if spec.U === :unequal
            u_new = (s1 .- B_new * s0) ./ T
        elseif spec.U === :equal
            ones_m = ones(Float64, m)
            r_u = s1 .- B_new * s0
            denom = T * dot(ones_m, Qinv * ones_m)
            u_scalar = denom > 0.0 ? dot(ones_m, Qinv * r_u) / denom : 0.0
            u_new = fill(u_scalar, m)
        elseif spec.U === :zero
            u_new = zeros(Float64, m)
        end

        # 3. M-step for Q (holding updated B_new, u_new)
        WQ = S11 .- S10 * B_new' .- B_new * S10' .+ B_new * S00 * B_new' .-
            s1 * u_new' .- u_new * s1' .+ (B_new * s0) * u_new' .+ u_new * (B_new * s0)' .+
            T .* (u_new * u_new')
        Q_new = _project_cov_constraint(WQ ./ T, spec.Q; floor = 1.0e-9)

        # 4. M-step for x0 (Holmes 2012 Eq. 11: when V0 = 0, x0 = (B'Q⁻¹B)⁻¹ B'Q⁻¹(x_{1|T} - u))
        x0_new = if fixed_x0
            Qnew_inv = try
                inv(cholesky(Symmetric(_ensure_psd(Q_new; floor = 1.0e-10))))
            catch
                pinv(Q_new)
            end
            BtQi = B_new' * Qnew_inv
            M0 = BtQi * B_new
            r0 = BtQi * (x_sm[2] .- u_new)
            try
                M0 \ r0
            catch
                pinv(M0) * r0
            end
        else
            copy(x_sm[1])
        end

        # 5. M-step for A (when free entries exist) using exact conditional E[y_t | Y]
        a_new = copy(a)
        if !isempty(free_a)
            Rinv_a = if spec.R === :zero
                Matrix{Float64}(I, n, n)
            else
                try
                    inv(cholesky(Symmetric(_ensure_psd(R; floor = 1.0e-10))))
                catch
                    pinv(R)
                end
            end
            sum_res_a = zeros(Float64, n)
            for t in 1:T
                oi = obs_idx[t]
                mi = mis_idx[t]
                xt = x_sm[t + 1]
                Zxt = Z * xt
                yhat = copy(Zxt .+ a)
                if !isempty(oi)
                    yhat[oi] .= obs_val[t]
                    if !isempty(mi) && spec.R !== :zero
                        Roo = R[oi, oi]
                        Rmo = R[mi, oi]
                        Δt = Rmo * pinv(Roo)
                        eo = obs_val[t] .- Zxt[oi] .- a[oi]
                        yhat[mi] .= Zxt[mi] .+ a[mi] .+ Δt * eo
                    end
                end
                sum_res_a .+= (yhat .- Zxt)
            end
            D_a = zeros(Float64, n, length(free_a))
            for (col, row) in enumerate(free_a)
                D_a[row, col] = 1.0
            end
            Ma = T .* (D_a' * Rinv_a * D_a)
            ra = D_a' * Rinv_a * sum_res_a
            af = try
                Ma \ ra
            catch
                pinv(Ma) * ra
            end
            a_new .= 0.0
            for (col, row) in enumerate(free_a)
                a_new[row] = af[col]
            end
        end

        # 6. M-step for R with exact missing-data conditional second moments (Holmes 2012 Eq. 14-16)
        R_new = copy(R)
        if spec.R !== :zero
            WR = zeros(Float64, n, n)
            for t in 1:T
                oi = obs_idx[t]
                mi = mis_idx[t]
                xt = x_sm[t + 1]
                Vt = V_sm[t + 1]
                Zxt = Z * xt

                if isempty(mi)
                    et = obs_val[t] .- Zxt .- a_new
                    WR .+= et * et' .+ Z * Vt * Z'
                elseif isempty(oi)
                    WR .+= R
                else
                    eo = obs_val[t] .- Zxt[oi] .- a_new[oi]
                    Roo = R[oi, oi]
                    Rmo = R[mi, oi]
                    Rmm = R[mi, mi]
                    F_oo = cholesky(Symmetric(_ensure_psd(Roo; floor = 1.0e-11)); check = false)
                    Δt = issuccess(F_oo) ? (Rmo / F_oo) : (Rmo * pinv(Roo))
                    Ωm = Rmm .- Δt * Rmo'
                    Ωm = 0.5 .* (Ωm .+ Ωm')

                    ehat = zeros(Float64, n)
                    ehat[oi] .= eo
                    ehat[mi] .= Δt * eo

                    Ct = zeros(Float64, n, m)
                    Zo = Z[oi, :]
                    Ct[oi, :] .= -Zo
                    Ct[mi, :] .= -(Δt * Zo)

                    WR .+= ehat * ehat' .+ Ct * Vt * Ct'
                    WR[mi, mi] .+= Ωm
                end
            end
            R_new = _project_cov_constraint(WR ./ T, spec.R; floor = 1.0e-9)
        end

        # Measure max parameter step and evaluate updated Kalman filter log-likelihood
        dp = max(
            norm(B_new .- B, Inf), norm(u_new .- u, Inf), norm(Q_new .- Q, Inf),
            norm(R_new .- R, Inf), norm(a_new .- a, Inf), norm(x0_new .- x0, Inf)
        )
        B, u, Q, R, a, x0 = B_new, u_new, Q_new, R_new, a_new, x0_new

        kf_new = _kalman_filter_smoother(obs_idx, obs_val, B, u, Q, Z, a, R, x0, V0)
        ll = kf_new.loglik
        kf = kf_new

        if iter >= 5 && abs(ll - prev_ll) <= tol * max(1.0, abs(ll)) &&
                dp <= 100.0 * sqrt(tol)
            converged = true
            break
        end
        prev_ll = ll
    end

    # Pack smoothed states x_{1|T}..x_{T|T} into a T × m matrix
    states = Matrix{Float64}(undef, T, m)
    state_vcov = Vector{Matrix{Float64}}(undef, T)
    for t in 1:T
        states[t, :] .= kf.x_sm[t + 1]
        state_vcov[t] = kf.V_sm[t + 1]
    end

    K = _count_marss_params(spec, n, m, free_a)
    aic = -2.0 * kf.loglik + 2.0 * K
    aicc = n_obs > K + 1 ? aic + 2.0 * K * (K + 1) / (n_obs - K - 1) : Inf

    return MARSSFit(
        spec, states, state_vcov, B, u, Q, R, a, Z, x0, V0,
        kf.loglik, aic, aicc, K, n_obs, converged, iters
    )
end

function fit_marss(
        Y::AbstractMatrix; B::Symbol = :unconstrained, Q::Symbol = :diagonal,
        R::Symbol = :diagonal, U::Symbol = :unequal, A::Symbol = :zero, Z = I,
        V0 = nothing, max_iter::Integer = 500, tol::Real = 1.0e-6
    )
    spec = MARSSSpec(; B = B, Q = Q, R = R, U = U, A = A, Z = Z, V0 = V0)
    return fit_marss(Y, spec; max_iter = max_iter, tol = tol)
end

"""
    marss_jacobian(fit::MARSSFit; taxa = String[], equilibrium = nothing, meta = nothing)
        -> Jacobian

Extract the discrete-time community interaction matrix `fit.B` from a [`MARSSFit`](@ref) as
a typed [`Jacobian`](@ref) (`time = :discrete`).

By default (`equilibrium = nothing`), the reference scale vector is set to
`sqrt.(max.(diag(fit.Q), 1e-12))` so that `ResilienceCore.pulse_covariance` defaults to the
estimated process-noise variance diagonal `Diagonal(diag(fit.Q))` and every metric in
`ResilienceCore` — including `resilience`, `reactivity`, `max_amplification`,
`stochastic_invariability`, `press_sensitivity`, `total_sensitivity`, and
`jacobian_profile` — applies directly. Pass `equilibrium = Float64[]` to omit a reference
state, or supply an explicit equilibrium vector.
"""
function marss_jacobian(
        fit::MARSSFit; taxa::AbstractVector{<:AbstractString} = String[],
        equilibrium::Union{Nothing, AbstractVector{<:Real}} = nothing,
        meta::Union{Nothing, MatrixMetadata} = nothing
    )
    m = size(fit.B, 1)
    taxa_vec = isempty(taxa) ? String[] : String[String(t) for t in taxa]
    md = if meta !== nothing
        meta
    else
        MatrixMetadata(;
            taxa = taxa_vec,
            state_variables = "MARSS latent states",
            derivation = "MARSS(1) discrete-time transition matrix B (B=$(fit.spec.B), Q=$(fit.spec.Q), R=$(fit.spec.R), logLik=$(round(fit.loglik; digits = 3)))"
        )
    end
    eq_vec = if equilibrium === nothing
        [sqrt(max(fit.Q[i, i], 1.0e-12)) for i in 1:m]
    elseif isempty(equilibrium)
        Float64[]
    else
        collect(Float64, equilibrium)
    end
    return Jacobian(fit.B, eq_vec; meta = md, time = :discrete)
end
