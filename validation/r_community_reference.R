#!/usr/bin/env Rscript
# Cross-language R reference for CommunityMatrices.jl using:
#   - MARSS 3.11.10 (complete & missing-data state-space models)
#   - rEDM 2.0.2    (Simplex, SMap, CCM on Sugihara et al. 2012 coupled logistic map)
#   - mvtnorm 1.4.1 (pmvnorm GenzBretz structural feasibility volumes S = 2, 3, 5, 10, 15)
#
# Run: Rscript validation/r_community_reference.R

suppressPackageStartupMessages({
  library(MARSS)
  library(rEDM)
  library(mvtnorm)
  library(jsonlite)
})

fix_dir <- file.path("test", "fixtures", "validation")
inp <- fromJSON(file.path(fix_dir, "shared_inputs.json"), simplifyVector = TRUE)

to_rmat <- function(x) {
  # Convert JSON array-of-rows (potentially with NULLs -> NA) to numeric matrix
  if (is.matrix(x)) return(matrix(as.numeric(x), nrow = nrow(x), ncol = ncol(x)))
  nr <- length(x)
  nc <- length(x[[1]])
  M <- matrix(NA_real_, nrow = nr, ncol = nc)
  for (i in seq_len(nr)) {
    row_i <- x[[i]]
    for (j in seq_len(nc)) {
      v <- row_i[[j]]
      M[i, j] <- if (is.null(v) || is.na(v)) NA_real_ else as.numeric(v)
    }
  }
  M
}

# ─── 1. MARSS 3.11.10 (complete + missing data) ──────────────────────────────

Y_comp <- to_rmat(inp$marss_complete$Y)    # T x n
Y_miss <- to_rmat(inp$marss_missing$Y)     # T x n

fit_marss_ref <- function(Y_tn, B_mod, Q_mod, R_mod, U_mod) {
  # MARSS expects n x T
  y_nt <- t(Y_tn)
  fit <- MARSS(
    y_nt,
    model = list(B = B_mod, Q = Q_mod, R = R_mod, U = U_mod, A = "zero", Z = "identity"),
    method = "kem",
    control = list(maxit = 2000, abstol = 1e-9, conv.test.slope.tol = 0.01),
    silent = TRUE
  )
  cf <- coef(fit, type = "matrix")
  list(
    B = unname(cf$B),
    U = as.numeric(cf$U),
    Q = unname(cf$Q),
    R = unname(cf$R),
    x0 = as.numeric(cf$x0),
    states = unname(t(fit$states)),   # T x m
    loglik = unbox(as.numeric(fit$logLik)),
    aic = unbox(as.numeric(fit$AIC)),
    aicc = unbox(as.numeric(fit$AICc)),
    convergence = unbox(as.integer(fit$convergence))
  )
}

marss_comp_uncon <- fit_marss_ref(Y_comp, "unconstrained", "diagonal and unequal", "diagonal and unequal", "unequal")
marss_comp_diag  <- fit_marss_ref(Y_comp, "diagonal and unequal", "diagonal and unequal", "equalvarcov", "equal")
marss_miss_uncon <- fit_marss_ref(Y_miss, "unconstrained", "diagonal and unequal", "diagonal and unequal", "unequal")

# ─── 2. rEDM 2.0.2 (Simplex, SMap, CCM) ──────────────────────────────────────

edm_in <- inp$edm_coupled_logistic
N_edm <- length(edm_in$x_bi)
df_bi <- data.frame(time = seq_len(N_edm), x = edm_in$x_bi, y = edm_in$y_bi)
df_uni <- data.frame(time = seq_len(N_edm), x = edm_in$x_uni, y = edm_in$y_uni)
df_lin <- data.frame(time = seq_len(N_edm), x = edm_in$x_lin)
lib_str <- paste("1", edm_in$lib_end)
pred_str <- paste(edm_in$pred_start, N_edm)

# Simplex across E = 1..5
E_vals <- edm_in$E_range
simplex_rho <- numeric(length(E_vals))
simplex_mae <- numeric(length(E_vals))
simplex_rmse <- numeric(length(E_vals))
for (i in seq_along(E_vals)) {
  sp <- Simplex(dataFrame = df_bi, lib = lib_str, pred = pred_str,
                E = E_vals[i], Tp = 1, columns = "x", target = "x")
  ok <- !is.na(sp$Observations) & !is.na(sp$Predictions)
  o <- sp$Observations[ok]
  p <- sp$Predictions[ok]
  simplex_rho[i] <- cor(o, p)
  simplex_mae[i] <- mean(abs(o - p))
  simplex_rmse[i] <- sqrt(mean((o - p)^2))
}

# SMap across thetas at E = 2 for nonlinear x_bi and linear x_lin
# Pass full-library knn = lib_end - E (98) so rEDM includes all library points without dropping 1.
thetas <- edm_in$thetas
knn_full <- edm_in$lib_end - 2
smap_rho_bi <- numeric(length(thetas))
smap_rmse_bi <- numeric(length(thetas))
smap_rho_lin <- numeric(length(thetas))
for (i in seq_along(thetas)) {
  sm <- SMap(dataFrame = df_bi, lib = lib_str, pred = pred_str,
             E = 2, Tp = 1, theta = thetas[i], knn = knn_full,
             columns = "x", target = "x")$predictions
  ok <- !is.na(sm$Observations) & !is.na(sm$Predictions)
  smap_rho_bi[i] <- cor(sm$Observations[ok], sm$Predictions[ok])
  smap_rmse_bi[i] <- sqrt(mean((sm$Observations[ok] - sm$Predictions[ok])^2))

  sml <- SMap(dataFrame = df_lin, lib = lib_str, pred = pred_str,
              E = 2, Tp = 1, theta = thetas[i], knn = knn_full,
              columns = "x", target = "x")$predictions
  okl <- !is.na(sml$Observations) & !is.na(sml$Predictions)
  smap_rho_lin[i] <- cor(sml$Observations[okl], sml$Predictions[okl])
}

# CCM on unidirectional (x -> y) and bidirectional coupled logistic
lib_str_ccm <- paste(edm_in$ccm_lib_sizes, collapse = " ")
ccm_bi <- CCM(dataFrame = df_bi, E = 2, Tp = 0, columns = "x", target = "y",
              libSizes = lib_str_ccm, sample = 40, seed = 42)
ccm_uni <- CCM(dataFrame = df_uni, E = 2, Tp = 0, columns = "x", target = "y",
               libSizes = lib_str_ccm, sample = 40, seed = 42)

# ─── 3. mvtnorm::pmvnorm (GenzBretz) for structural feasibility volume ───────

struct_ref <- list()
for (nm in names(inp$structural_matrices)) {
  A <- to_rmat(inp$structural_matrices[[nm]])
  S <- nrow(A)
  Sigma <- solve(crossprod(A))
  Corr <- cov2cor(Sigma)
  set.seed(101)
  val <- pmvnorm(
    lower = rep(0, S),
    upper = rep(Inf, S),
    mean = rep(0, S),
    corr = Corr,
    algorithm = GenzBretz(maxpts = 250000, abseps = 1e-7, releps = 1e-7)
  )
  omega_val <- as.numeric(val)
  err_val <- as.numeric(attr(val, "error"))
  struct_ref[[nm]] <- list(
    S = unbox(S),
    Omega = unbox(omega_val),
    omega_scaled = unbox(omega_val^(1 / S)),
    error = unbox(err_val)
  )
}

out <- list(
  provenance = list(
    R = unbox(R.version.string),
    MARSS = unbox(as.character(packageVersion("MARSS"))),
    rEDM = unbox(as.character(packageVersion("rEDM"))),
    mvtnorm = unbox(as.character(packageVersion("mvtnorm"))),
    jsonlite = unbox(as.character(packageVersion("jsonlite")))
  ),
  marss_complete_unconstrained = marss_comp_uncon,
  marss_complete_diag_equal = marss_comp_diag,
  marss_missing_unconstrained = marss_miss_uncon,
  edm = list(
    E_range = E_vals,
    simplex_rho = simplex_rho,
    simplex_mae = simplex_mae,
    simplex_rmse = simplex_rmse,
    thetas = thetas,
    smap_rho_bi = smap_rho_bi,
    smap_rmse_bi = smap_rmse_bi,
    smap_rho_lin = smap_rho_lin,
    ccm_lib_sizes = ccm_bi$LibSize,
    ccm_bi_x_causes_y = ccm_bi[["y:x"]],
    ccm_bi_y_causes_x = ccm_bi[["x:y"]],
    ccm_uni_x_causes_y = ccm_uni[["y:x"]],
    ccm_uni_y_causes_x = ccm_uni[["x:y"]]
  ),
  structural_genz = struct_ref
)

out_path <- file.path(fix_dir, "r_community_reference.json")
write_json(out, out_path, pretty = TRUE, digits = 12, auto_unbox = FALSE)
cat("Wrote", out_path, "\n")
