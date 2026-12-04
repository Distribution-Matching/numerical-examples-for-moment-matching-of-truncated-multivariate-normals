# Numerical examples for moment matching of truncated multivariate normals

Reproducibility scripts for the numerical examples in the paper
*Moment Matching of Box-Truncated Elliptical Distributions, with
Efficient Implementation for the Multivariate Normal and Student-t* (Carrizo Molina & Nazarathy).

## Companion artefacts

- Julia package: <https://github.com/Distribution-Matching/TruncatedDistributions.jl>

## Layout

```
experiments/moment_table.jl      # paper moment-cost table, normal rows: every
                                 #   example with n ≤ 4, on the standardised problem
experiments/gradient_table.jl    # paper gradient-cost table, normal columns:
                                 #   closed form vs AD vs FD, n = 1, …, 10
experiments/bcd_trace.jl         # earlier draft's Figure 2 (data): a worked hybrid-BCD
                                 #   run at n = 6 (subset path, accept/reject, loss)
experiments/bcd_trace_plot.py    # earlier draft's Figure 2 (plot): the loss curve with
                                 #   sub-blocks S labelled along it (needs matplotlib)
experiments/fit_table.jl         # FD / AD columns of the fit tables; also the earlier draft's
                                 #   warm-start and hybrid-BCD tables, n = 2, …, 10
experiments/fit_table_closed.jl  # paper normal fit table: NEWUOA / explicit /
                                 #   explicit+WS, rows 2.1–8.2 (FD/AD from fit_table.jl)
experiments/tmvtnorm_comparison.jl  # paper "maximum likelihood from data": fit_mvnormal vs
                                 #   package tmvtnorm (mle.tmvnorm, gmm.tmvnorm) on
                                 #   truncated-normal data, n = 2, …, 5 (calls R)
experiments/tmvtnorm_fit.R       # R half of the above (sampling + tmvtnorm fits)
experiments/tmvtnorm_loglik.R    # log-likelihood / residual check with tmvtnorm's
                                 #   own dtmvnorm and mtmvnorm
experiments/tmvtnorm_adapter.jl  # tmvtnorm as a moment matcher on the fit-table
experiments/tmvtnorm_adapter.R   #   targets, via an in-box pseudo-data set (calls R)
experiments/t_fit_table.jl       # paper Student-t fit table: FD / AD / NEWUOA /
                                 #   explicit / explicit+WS, n = 2, …, 5
                                 #   (METHODS, ROWS env vars select a subset)
experiments/fit_tables_latex.jl  # rows of the paper's normal and t fit tables,
                                 #   with the speedup column, from the fit outputs
experiments/run_pending_2026-12-02.sh  # the 2026-12-02 rerun, in order
experiments/run_final_2026-12-03.sh    #   (second stage)
experiments/t_limit.jl           # paper normal-limit table: t_ν fits for
                                 #   ν = 5, 10, 20, 40 vs the normal fit, every
                                 #   example with 2 ≤ n ≤ 4
experiments/t_generic_loss.jl    # type-generic cubature loss of the t (FD/AD baselines)
experiments/t_moment_table.jl    # paper moment-cost table, t rows (as above)
experiments/state_counts.jl      # states the recursion evaluates per example
                                 #   (states column of the moment-cost table)
experiments/moment_tables_latex.jl  # rows of the paper's moment-cost table from
                                 #   the three outputs above
experiments/momtrunc_moment_table.jl  # moment tables of the paper's moment-cost table:
experiments/momtrunc_moment_table.R   #   TruncatedDistributions.jl vs R package MomTrunc,
                                 #   normal and t_7 (calls R)
experiments/t_gradient_table.jl  # paper gradient-cost table, t columns (closed form
                                 #   vs ForwardDiff vs FD), n = 1, …, 10
                                 #   (example ids as arguments select a subset)
experiments/intro_example.jl     # paper introduction: the worked n = 3 example
                                 #   (forward moments; normal and t_5 fits)
experiments/intro_figure.py      # paper Figure 1: the introduction's worked n = 3
                                 #   example (dots + wall marginals; needs matplotlib)
experiments/example_moments.jl   # paper test-problem table: box probability and truncated
                                 #   moments of each example (normal, t_4, t_10)
experiments/example_2_3_longrun.jl  # paper §6: example 2.3 run past the caps
experiments/results/             # captured benchmark outputs, dated
```

Earlier exploratory and diagnostic scripts are preserved in this
repository's git history (the `experiments/package-legacy/` directory,
prior to its removal).

## Running

Scripts are plain Julia, runnable from the top of this repo. All paper
timings are single-threaded:

```sh
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/moment_table.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/gradient_table.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/fit_table.jl      # all three tables
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/fit_table.jl A    # one table (A, B, or C)
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/fit_table_closed.jl  # paper normal fit table: NEWUOA / explicit /
                                 #   explicit+WS, rows 2.1–8.2 (FD/AD from fit_table.jl)
experiments/tmvtnorm_comparison.jl
Rscript experiments/tmvtnorm_loglik.R experiments/results/tmvtnorm
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/t_fit_table.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/t_gradient_table.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/fit_table_closed.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/t_moment_table.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/momtrunc_moment_table.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/t_limit.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/intro_example.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/tmvtnorm_adapter.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/example_moments.jl
OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/example_2_3_longrun.jl
```

The `tmvtnorm` comparison needs R with the `tmvtnorm` package on the
`PATH`; set `REUSE_R=1` to re-score saved R fits without refitting.
The MomTrunc comparison needs R with the `MomTrunc` and `microbenchmark`
packages; `REUSE_R=1` likewise re-scores its saved R output.
The scripts need TruncatedDistributions.jl 0.7 or later, which implements
the paper's averaged Frobenius loss
`L = ½·(1/n)‖μA − μ̃‖² + γ·½·(1/n²)‖ΣA − Σ̃‖²_F`, computed on the
standardised problem, and its log-Cholesky parameter vector.

Each script prints a human-readable summary plus ready-to-paste LaTeX
table rows. Dependencies are declared in `experiments/Project.toml`.
The paper's moment-cost and fit tables are written from the dated
outputs by two standard-library scripts:

```sh
julia experiments/moment_tables_latex.jl 2026-12-02 2026-12-04 2026-12-04 <paper>/sections
julia experiments/fit_tables_latex.jl    2026-12-02 <paper>/sections
```

The moment-cost table works on the standardised problem of the paper
(Section 2): each example is shifted and scaled by its own truncated
mean and standard deviations, so that every conditional moment
E[Z^κ | Z ∈ Aᶻ] is of order one, and errors are absolute. (Relative
errors are ill-posed there, since E[Z] = 0.) The direct cubature's
absolute tolerance is set on the same scale, at rtol·P(Z ∈ Aᶻ).

### Run times

The rerun of the loss-dependent benchmarks on 2026-11-30 (results
`experiments/results/*_2026-11-30.txt`, TruncatedDistributions.jl at
c2e8c7c) ran the scripts one after another, single-threaded, on an Apple
M-series laptop. It took **about 1 h 48 min** in total:

| script | wall-clock |
|---|---|
| `intro_example.jl` | 1 min |
| `fit_table_closed.jl` | 8 min |
| `fit_table.jl A` (FD and AD) | 22 min |
| `t_fit_table.jl` | 52 min |
| `tmvtnorm_adapter.jl` | 13 min |
| `tmvtnorm_comparison.jl` | 5 min |
| `tmvtnorm_loglik.R` | < 1 min |
| `t_limit.jl` | 2 min |
| `example_2_3_longrun.jl` | 5 min |

The times include Julia start-up and compilation.

The rerun of 2026-12-02/03 (results `experiments/results/*_2026-12-02.txt`,
TruncatedDistributions.jl 0.7.0 at 42e4ddd; scripts
`run_pending_2026-12-02.sh` and `run_final_2026-12-03.sh`) brought the
moment-cost table to every example with n ≤ 4 on the standardised
problem, extended the t gradient timings to n = 10 and the normal limit
to every example with n ≤ 4, and timed the fits to 0.1 ms for the
speedup columns. It took **about 3 h 28 min** in total:

| script | wall-clock |
|---|---|
| `moment_table.jl` | 36 min |
| `t_moment_table.jl` | 54 min |
| `t_gradient_table.jl 7.1 8.1 10.1` | 18 min |
| `t_limit.jl` | 3 min |
| `fit_table_closed.jl` | 8 min |
| `fit_table.jl A` (FD and AD) | 22 min |
| `tmvtnorm_adapter.jl` | 13 min |
| `t_fit_table.jl` | 54 min |

The update of 2026-12-04 (results `experiments/results/*_2026-12-04.txt`,
same package version) reran two scripts. `t_moment_table.jl` now also
computes, by both methods, the moments of order ≤ 2 of the helper law t_5
that the gradient needs (Corollary 1(b)), so the t rows of the moment-cost
table cover every moment one gradient needs. `t_limit.jl` moved to
ν = 5, 10, 20, 40 and to the deterministic `:hcubature` base case, whose
accuracy removes the noise floor the randomised QMC put under the smallest
location distances. `state_counts.jl` gives the box-probability column.

| script | wall-clock |
|---|---|
| `t_limit.jl` | about 17 min |
| `t_moment_table.jl` | 52 min |
| `state_counts.jl` | seconds |

## Numbers quoted in the paper's text

Most numbers in the paper's benchmarks section are read off its tables,
whose rows the scripts above print. The ones that appear only in the
text come from these files in `experiments/results/`.

| claim in the text | file | where |
|---|---|---|
| Example 3.5's box holds 12% of the normal mass | `example_moments_2026-11-25.txt` | row `3.5\|normal`, third field, m^(0) = 0.11935 (fields: example, law, m^(0), truncated mean, truncated covariance, QMC spread) |
| AD agrees with the closed form to machine precision at n = 1 | `gradient_bench_2026-11-02.txt`, `t_gradient_table_2026-11-02.txt` | column `AD err`, rows 1.1 and 1.2: 7e-15 to 1.2e-14 |
| AD agrees to 1e-9 for the t at n = 2, where both use cubature | `t_gradient_table_2026-11-02.txt` | column `AD err`, rows 2.1 and 2.4: 8.0e-10, 9.2e-10 |
| otherwise AD agrees at the 1e-8 to 4e-4 level of the QMC noise | both gradient files | column `AD err`, rows 2.1, 2.4, 3.1: 1.5e-8 to 3.4e-4 |
| FD sits at its O(ε) floor, about 1e-4 | both gradient files | column `FD err`: 1.0e-4 to 3.9e-4 |
| maximum likelihood from data: our residuals, times, and `mle.tmvnorm`'s | `tmvtnorm_comparison_2026-11-30.txt` | second block, columns `time`, `max\|Δμ_A\|`, `max\|ΔΣ_A\|` |
| normal-limit fits all reach a loss below 1e-10 | `t_limit_2026-12-04.txt` | column `loss`, largest 9.8e-11 |
| box probabilities per example (moment-cost table) | `state_counts_2026-12-04.txt` | one row per example |

The AD error is the largest relative error over the gradient's
components, and the FD error the relative error in norm, both against
the closed form (see the header of `gradient_table.jl`).

## Study summaries

### TruncatedDistributions.jl vs MomTrunc on the moment tables (2026-11-13)

Script: `experiments/momtrunc_moment_table.jl` (+ `.R`). Output:
`experiments/results/momtrunc_moment_table_2026-11-13.txt`, R exchange
files in `experiments/results/momtrunc/`.

*Question.* The paper's moment-cost table times the recursion of
TruncatedDistributions.jl against direct cubature. How does it compare
with the R package MomTrunc 6.1 (`momentsTMD`), which implements the same
recursions (Kan–Robotti for the normal, Galarza et al. 2021 for the t)?

*Setup.* The examples and moment sets of the paper table: all moments of
order at most 4 for examples 2.1, 2.4, 3.1, 3.3, and the single moment
x1·x2·x3·x4 for 4.1, for the normal and for the t_7 (the order-4 table
the gradient needs when fitting a t_5), with (μ, Σ, A) as in the
example. Julia uses exactly the settings of `moment_table.jl` and
`t_moment_table.jl` (Genz–Bretz QMC base case). `momentsTMD` returns the
grid of all moments componentwise below its `kappa` argument, so three
call patterns are timed: one call per moment, one call per maximal
moment, and a single call with `kappa = (4, …, 4)`. The last fails for
the t, since MomTrunc requires an integer ν greater than the total order.
The fastest valid pattern is reported. Times are minimum wall-clock,
single-threaded, both packages in the same session on the same machine
(Apple Silicon, R 4.5.1, Julia with OPENBLAS_NUM_THREADS=1). Errors are
maximum relative errors of the conditional moments E[X^κ | X ∈ A],
|κ| ≥ 1, against the cubature references of the two paper scripts.
MomTrunc does not return the box probability, so its time covers M − 1
moments and the Julia time all M.

*Results.*

| law | ex. | n | M | Julia time | Julia err | MomTrunc time | MomTrunc err | MomTrunc / Julia |
|---|---|---|---|---|---|---|---|---|
| normal | 2.1 | 2 | 15 | 451 µs | 2.8e-8 | 965 µs | 2.0e-10 | 2.1× |
| normal | 2.4 | 2 | 15 | 409 µs | 5.3e-5 | 943 µs | 1.7e-11 | 2.3× |
| normal | 3.1 | 3 | 35 | 4.9 ms | 7.1e-6 | 5.5 ms | 6.1e-5 | 1.1× |
| normal | 3.3 | 3 | 35 | 2.8 ms | 1.1e-6 | 5.5 ms | 1.5e-7 | 2.0× |
| normal | 4.1 | 4 | 1 | 19.9 ms | 3.1e-9 | 2.0 ms | 1.4e-11 | 0.1× |
| t_7 | 2.1 | 2 | 15 | 18.5 ms | 4.6e-10 | 51.6 ms | 6.2e-5 | 2.8× |
| t_7 | 2.4 | 2 | 15 | 5.5 ms | 7.2e-11 | 51.5 ms | 6.1e-3 | 9.3× |
| t_7 | 3.1 | 3 | 35 | 122 ms | 1.1e-6 | 801 ms | 1.3e-4 | 6.6× |
| t_7 | 3.3 | 3 | 35 | 373 ms | 3.8e-6 | 472 ms | 5.7e-5 | 1.3× |
| t_7 | 4.1 | 4 | 1 | 494 ms | 1.4e-6 | 589 ms | 1.5e-5 | 1.2× |

*Findings.*
- On full order-4 tables, TruncatedDistributions.jl is 1.1–2.3× faster
  than MomTrunc for the normal and 1.3–9.3× faster for the t_7.
- For the t_7 it is also one to two orders of magnitude more accurate
  (MomTrunc errors 1.5e-5 to 6.1e-3, Julia 7e-11 to 4e-6).
- For the normal, MomTrunc is often more accurate (its base case is
  mvtnorm's `pmvnorm`, exact in two dimensions), and on the single
  moment of 4.1 it is 10× faster. There it computes only the 16 moments
  below (1,1,1,1), while TruncatedDistributions.jl builds the recursion
  states for all orders up to `max_moment_levels = 4`.
- The two packages differ by small constant factors, not orders of
  magnitude. The gains in the paper come from the recursion (against
  direct cubature) and from the closed-form gradient, not from the
  implementation language.
