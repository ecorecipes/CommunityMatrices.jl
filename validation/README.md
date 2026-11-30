# Cross-language validation for CommunityMatrices.jl

This directory generates deterministic cross-language reference fixtures comparing
`CommunityMatrices.jl` against R reference packages:

- **R `MARSS 3.11.10`** (`MARSS(...)`): complete and missing-data multivariate autoregressive
  state-space models (exact log-likelihood, AIC, AICc, `B`, `U`, `Q`, `R`, smoothed states);
- **R `rEDM 2.0.2`** (`Simplex`, `SMap`, `CCM`): Sugihara et al. (2012) coupled logistic map
  benchmarks for Simplex projection, S-map nonlinearity, and Convergent Cross Mapping;
- **R `mvtnorm 1.4.1`** (`pmvnorm(..., algorithm = GenzBretz())`): structural feasibility
  volumes `Ω(A)` and per-species `ω(A) = Ω(A)^(1/S)` for `S = 2, 3, 5, 10, 15`.

## Regenerating fixtures

```bash
julia -e 'using Pkg; Pkg.activate(; temp=true); Pkg.add("JSON"); include("validation/make_inputs.jl")'
Rscript validation/r_community_reference.R
```

The resulting JSON files live in `test/fixtures/validation/` and are verified in pure Julia
by `test/test_validation.jl` during `Pkg.test()`.
