# Generate deterministic validation inputs for CommunityMatrices.jl cross-language tests.
# Run: julia -e 'using Pkg; Pkg.activate(; temp=true); Pkg.add("JSON"); include("validation/make_inputs.jl")'

using JSON
using LinearAlgebra
using Random

rng = MersenneTwister(20260402)

# 1. MARSS complete 2-species dataset (T = 150, strongly persistent & well-identified Q, R)
T_m = 150
B_true = [0.85 -0.15; 0.12 0.80]
u_true = [0.10, -0.05]
q_sd = [0.30, 0.25]
r_sd = [0.35, 0.30]
X_true = zeros(Float64, T_m, 2)
let x_prev = [0.6, -0.4]
    for t in 1:T_m
        x_cur = B_true * x_prev .+ u_true .+ q_sd .* randn(rng, 2)
        X_true[t, :] = x_cur
        x_prev = x_cur
    end
end
Y_complete = X_true .+ randn(rng, T_m, 2) .* r_sd'

# 2. MARSS dataset with ~8% missing observations (including one fully missing survey t = 55)
Y_missing = Matrix{Union{Nothing,Float64}}(undef, T_m, 2)
for t in 1:T_m, j in 1:2
    Y_missing[t, j] = Y_complete[t, j]
end
missing_coords = [(12, 1), (20, 2), (30, 1), (55, 1), (55, 2), (70, 2),
                  (80, 1), (95, 2), (110, 1), (120, 2), (130, 1), (140, 2)]
for (t, j) in missing_coords
    Y_missing[t, j] = nothing
end

# 3. Sugihara et al. (2012) coupled logistic map:
#    Bidirectional asymmetric: x[t+1] = x[t]*(3.8 - 3.8*x[t] - 0.02*y[t]),
#                              y[t+1] = y[t]*(3.5 - 3.5*y[t] - 0.10*x[t])
#    Unidirectional chaotic (x -> y only, no generalized synchrony):
#                              x[t+1] = x[t]*(3.8 - 3.8*x[t]),
#                              y[t+1] = y[t]*(3.7 - 3.7*y[t] - 0.08*x[t])
N_edm = 200
x_bi = Vector{Float64}(undef, N_edm)
y_bi = Vector{Float64}(undef, N_edm)
x_bi[1], y_bi[1] = 0.4, 0.2
for t in 1:(N_edm - 1)
    x_bi[t + 1] = x_bi[t] * (3.8 - 3.8 * x_bi[t] - 0.02 * y_bi[t])
    y_bi[t + 1] = y_bi[t] * (3.5 - 3.5 * y_bi[t] - 0.10 * x_bi[t])
end

x_uni = Vector{Float64}(undef, N_edm)
y_uni = Vector{Float64}(undef, N_edm)
x_uni[1], y_uni[1] = 0.4, 0.2
for t in 1:(N_edm - 1)
    x_uni[t + 1] = x_uni[t] * (3.8 - 3.8 * x_uni[t])
    y_uni[t + 1] = y_uni[t] * (3.7 - 3.7 * y_uni[t] - 0.08 * x_uni[t])
end

# Linear AR(2) stochastic control series (for S-map nonlinearity negative control)
x_lin = zeros(Float64, N_edm)
for t in 3:N_edm
    x_lin[t] = 0.7 * x_lin[t - 1] - 0.25 * x_lin[t - 2] + 0.3 * randn(rng)
end

# 4. Interaction matrices A for structural feasibility volume across S = 2, 3, 5, 10, 15
function make_community_matrix(rng, S::Int, strength::Float64)
    A = -Matrix{Float64}(I, S, S)
    for i in 1:S, j in 1:S
        i == j && continue
        # Mixed competitive/facilitative interactions scaled to stay well-conditioned
        A[i, j] = -strength * (0.3 + 0.7 * rand(rng)) / sqrt(S)
    end
    return A
end

A_dict = Dict{String,Any}()
A_dict["S2"] = [[-1.0, -0.45], [-0.25, -1.0]]
A_dict["S3"] = [[-1.0, -0.35, -0.15], [-0.20, -1.0, -0.40], [-0.10, -0.25, -1.0]]
for (label, S, str) in (("S5", 5, 0.35), ("S10", 10, 0.30), ("S15", 15, 0.28))
    M = make_community_matrix(rng, S, str)
    A_dict[label] = [[M[i, j] for j in 1:S] for i in 1:S]
end

payload = Dict("marss_complete" =>
                   Dict("Y" => [[Y_complete[t, j] for j in 1:2] for t in 1:T_m]),
               "marss_missing" =>
                   Dict("Y" => [[Y_missing[t, j] for j in 1:2] for t in 1:T_m]),
               "edm_coupled_logistic" => Dict("x_bi" => x_bi,
                                              "y_bi" => y_bi,
                                              "x_uni" => x_uni,
                                              "y_uni" => y_uni,
                                              "x_lin" => x_lin,
                                              "lib_end" => 100,
                                              "pred_start" => 101,
                                              "E_range" => [1, 2, 3, 4, 5],
                                              "thetas" => [0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0],
                                              "ccm_lib_sizes" => [20, 50, 100, 150, 185]),
               "structural_matrices" => A_dict)

out_dir = joinpath(@__DIR__, "..", "test", "fixtures", "validation")
mkpath(out_dir)
out_path = joinpath(out_dir, "shared_inputs.json")
open(out_path, "w") do io
    return JSON.print(io, payload, 2)
end
println("Wrote ", out_path)
