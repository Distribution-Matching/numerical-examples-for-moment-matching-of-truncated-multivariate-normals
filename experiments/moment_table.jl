#=
moment_table.jl

Populates Table~\ref{tab:kr-bench} in section "On efficient computation of
truncated moments" of the paper "Moment Matching of Box-Truncated
Elliptical Distributions, with Efficient Implementation for the
Multivariate Normal and Student-t". For each (μ, Σ, A) configuration,
compute every primitive moment {m^{(κ)} : 0 ≤ |κ| ≤ 4} of the
standardised problem via
    (a) the Kan–Robotti recursion with the Genz–Bretz QMC base case
        (TruncatedDistributions.jl with set_kr_base_backend!(:mvnormalcdf)),
        m = 10_000 QMC samples per box probability (package default);
    (b) direct adaptive cubature on each moment integral
        (HCubature.jl at rtol = 1e-6, and absolute tolerance 1e-6 on the
        scale of the moments, 1e-6·P(A)).
Each example is standardised as in the paper (Section 2): with m and
D = diag(S)^{1/2} the truncated mean and standard deviations of X,
Z = D⁻¹(X − m) is truncated normal N(D⁻¹(μ − m), D⁻¹ΣD⁻¹) on
Aᶻ = D⁻¹(A − m), the scale on which the solver computes the loss. Its
conditional moments E[Z^κ | Z ∈ Aᶻ], 1 ≤ |κ| ≤ 4, are all of order one,
and the error column is their maximum absolute error. (A relative error
is ill-posed here: the first moments of Z vanish, and on symmetric boxes
so do others.) A tight-tolerance hcubature run gives the reference. Infinite bounds are mapped to a bounded
interval by a change of variables (`hcubature_inf`) for the cubature
methods, as in t_moment_table.jl; the Kan–Robotti recursion handles ±Inf
natively via the Genz–Bretz separation-of-variables step.

The configurations tie back to the bundled
`TruncatedDistributions.get_example(n = n, index = k)` panel used
elsewhere in the paper, plus the Genz–Bretz textbook example
(Genz & Bretz 2009, §1.3.1) at n = 3.

Run from the repository root:
    julia --project=experiments experiments/moment_table.jl
=#

using Pkg
Pkg.activate(@__DIR__)

using TruncatedDistributions
using Distributions
using HCubature
using BenchmarkTools
using LinearAlgebra
using Printf
using Random

# All paper timings are single-thread: multithreaded OpenBLAS thrashes
# on the recursion's many tiny (k ≤ n) triangular solves.
BLAS.set_num_threads(1)

# ----------------------------------------------------------------------
# Configurations
# ----------------------------------------------------------------------

struct Config
    name::String                    # short label, e.g. "2.1"
    n::Int                          # dimension
    descr::String                   # human-readable description
    μ::Vector{Float64}
    Σ::Matrix{Float64}
    a::Vector{Float64}              # may contain -Inf
    b::Vector{Float64}              # may contain +Inf
    # If non-empty, only these κ are evaluated (and compared). When
    # empty, the full order-≤4 multi-index set is used.
    single_κ::Union{Nothing, Vector{Int}}
    # If true, skip the direct-hcubature comparison (e.g. when the
    # cubature on the full moment table is infeasible).
    skip_hcubature::Bool
end

# Fixed seed of the QMC base case, so that errors reproduce run to run.
const SEED = 20261202

# The example, standardised by its own truncated mean m and standard
# deviations D: Z = D⁻¹(X − m) ~ N(D⁻¹(μ − m), D⁻¹ΣD⁻¹) truncated to
# D⁻¹(A − m). Any fixed (m, D) defines the coordinates; these come from
# the recursion with the seeded base case.
function bundled_config(label, n, idx, descr;
                        single_κ = nothing, skip_hcubature = false)
    ex = TruncatedDistributions.get_example(n = n, index = idx)
    μ, Σ = Vector{Float64}(ex.μ), Matrix{Float64}(ex.Σ)
    a, b = Vector{Float64}(ex.a), Vector{Float64}(ex.b)
    set_kr_base_backend!(:mvnormalcdf); set_kr_base_rng!(MersenneTwister(SEED))
    d = TruncatedMvNormal(μ, Σ, a, b)
    m = Vector{Float64}(mean(d)); D = sqrt.(diag(Matrix(cov(d))))
    Σᶻ = Σ ./ (D * D'); Σᶻ = (Σᶻ + Σᶻ') / 2
    return Config(label, n, descr, (μ - m) ./ D, Σᶻ, (a - m) ./ D, (b - m) ./ D,
                  single_κ, skip_hcubature)
end

const CONFIGS = [
    # --- KR vs hcubature on the full moment table (n = 2, 3) ---
    # Every test example with n ≤ 4 (the paper's appendix of test problems), so that no selection is made.
    bundled_config("2.1", 2, 1, "bundled n=2 ex 1: off-centre, mild correlation"),
    bundled_config("2.2", 2, 2, "bundled n=2 ex 2"),
    bundled_config("2.3", 2, 3, "Manjunath–Wilhelm 2021 Ex. 1: semi-infinite"),
    bundled_config("2.4", 2, 4, "bundled n=2 ex 4: centred, mildly correlated, tight box"),
    bundled_config("2.5", 2, 5, "Wilhelm–Manjunath 2010: semi-infinite"),
    bundled_config("3.1", 3, 1, "bundled n=3 ex 1: off-centre, finite asymmetric box"),
    bundled_config("3.2", 3, 2, "bundled n=3 ex 2: semi-infinite"),
    bundled_config("3.3", 3, 3, "Genz–Bretz Phi3ex (G&B 2009 §1.3.1): centred, semi-infinite"),
    bundled_config("3.4", 3, 4, "Manjunath–Wilhelm 2021 Ex. 2: semi-infinite"),
    bundled_config("3.5", 3, 5, "MomTrunc documentation example"),
    # --- Full order-≤4 table (70 moments) at n = 4 ---
    bundled_config("4.1", 4, 1, "bundled n=4 ex 1: full moment table"),
    # The former KR-only scalability sweep (n = 5, 6, 7) has moved to
    # gradient_table.jl, where the closed-form gradient column carries
    # the same scaling information for the paper's gradient-cost table.
]

# ----------------------------------------------------------------------
# Multi-index enumeration: |κ| ≤ L over n dimensions
# ----------------------------------------------------------------------

function multiindices(n::Int, L::Int)
    out = Vector{Vector{Int}}()
    function rec(prefix, remaining)
        if length(prefix) == n - 1
            push!(out, vcat(prefix, remaining))
            return
        end
        for k in 0:remaining
            rec(vcat(prefix, k), remaining - k)
        end
    end
    for total in 0:L
        rec(Int[], total)
    end
    return out
end

# ----------------------------------------------------------------------
# Method (a): KR + Genz–Bretz QMC via TruncatedDistributions.jl
# ----------------------------------------------------------------------

function moments_kr_qmc(cfg::Config, κs)
    set_kr_base_backend!(:mvnormalcdf)
    set_kr_base_rng!(MersenneTwister(SEED))
    d = TruncatedMvNormal(cfg.μ, cfg.Σ, cfg.a, cfg.b; max_moment_levels = 4)
    out = Dict{Vector{Int}, Float64}()
    for κ in κs
        out[κ] = raw_moment(d, κ)
    end
    return out
end

# ----------------------------------------------------------------------
# Method (b): direct adaptive cubature on each moment, with ±Inf mapped
# to a bounded interval by hcubature_inf's change of variables.
# ----------------------------------------------------------------------

function moment_hcubature(cfg::Config, κ; rtol, atol, maxevals)
    nrm = MvNormal(cfg.μ, cfg.Σ)
    integrand = x -> begin
        p = 1.0
        @inbounds for i in eachindex(κ)
            if κ[i] != 0
                p *= x[i]^κ[i]
            end
        end
        return p * pdf(nrm, x)
    end
    val, _ = hcubature_inf(integrand, cfg.a, cfg.b;
                       rtol = rtol, atol = atol, maxevals = maxevals)
    return val
end

# The moments of the standardised law are P(A)·E[Z^κ | A] with E[Z^κ | A]
# of order one, and some vanish (E[Z] = 0). A purely relative tolerance
# would demand those to absolute precision, so the absolute tolerance is
# set on the scale of the moments: atol = atol_rel · P(A), with P(A) the
# first (κ = 0) integral.
function moments_hcubature(cfg::Config, κs; rtol, atol_rel, maxevals = 50_000_000)
    out = Dict{Vector{Int}, Float64}()
    z = zeros(Int, cfg.n)
    p = moment_hcubature(cfg, z; rtol = rtol, atol = 0.0, maxevals = maxevals)
    for κ in κs
        out[κ] = κ == z ? p :
                 moment_hcubature(cfg, κ; rtol = rtol, atol = atol_rel * p,
                                  maxevals = maxevals)
    end
    return out
end

# Reference: tight-tolerance hcubature, two orders of magnitude tighter
# than the timed cubature (rtol = atol_rel = 1e-6) and four tighter than
# the Genz–Bretz QMC base case (~1e-4 on the standardised scale).
moments_reference(cfg::Config, κs) =
    moments_hcubature(cfg, κs; rtol = 1e-8, atol_rel = 1e-10,
                      maxevals = 50_000_000)

# ----------------------------------------------------------------------
# Accuracy metric: max absolute error of the conditional moments
# E[Z^κ | Z ∈ Aᶻ] = m^{(κ)} / m^{(0)}, 1 ≤ |κ| ≤ 4, of the standardised law.
# ----------------------------------------------------------------------

function max_abserr(approx::Dict, ref::Dict, κs)
    z = zeros(Int, length(first(κs)))
    return maximum(abs(approx[κ] / approx[z] - ref[κ] / ref[z])
                   for κ in κs if sum(κ) ≥ 1)
end

# ----------------------------------------------------------------------
# Output formatters for the LaTeX table rows
# ----------------------------------------------------------------------

fmt_time(t) = t < 1e-3 ? @sprintf("%.0f\\,\\textmu s", t * 1e6) :
              t < 1.0  ? @sprintf("%.1f\\,ms",        t * 1e3) :
                         @sprintf("%.2f\\,s",         t)

fmt_err(e) = e < 1e-12 ? @sprintf("%.1g", e) :
                         @sprintf("%.1e", e)

fmt_speedup(s) = @sprintf("%.0f\\times", s)

# ----------------------------------------------------------------------
# Per-configuration: reference + (KR+QMC, hcubature) timings + errors
# ----------------------------------------------------------------------

struct ConfigResult
    name::String
    n::Int
    M::Int                      # number of moments evaluated
    kr_time::Float64
    kr_err::Float64
    hc_time::Union{Float64, Nothing}   # `nothing` if skipped
    hc_err::Union{Float64, Nothing}
end

function run_config(cfg::Config; kr_samples = 5, kr_seconds = 30,
                                 hc_samples = 2, hc_seconds = 60)
    κs = cfg.single_κ === nothing ? multiindices(cfg.n, 4) : [cfg.single_κ]
    M = length(κs)

    if cfg.skip_hcubature
        @info "config $(cfg.name) (n = $(cfg.n), M = $M): KR only (skip_hcubature)"
        # No reference: kr_err is reported as NaN for the scalability sweep.
        moments_kr = moments_kr_qmc(cfg, κs)
        kr_time = @belapsed moments_kr_qmc($cfg, $κs) samples=kr_samples seconds=kr_seconds
        r = ConfigResult(cfg.name, cfg.n, M, kr_time, NaN, nothing, nothing)
        @info "config $(cfg.name): DONE  KR $(fmt_time(r.kr_time))  (no hcubature reference)"
        return r
    end

    @info "config $(cfg.name) (n = $(cfg.n), M = $M): computing tight-tolerance reference..."
    t_ref = @elapsed (ref = moments_reference(cfg, κs))
    @info "config $(cfg.name): reference ready in $(round(t_ref, digits = 2)) s"

    @info "config $(cfg.name): timing KR + Genz–Bretz QMC..."
    moments_kr = moments_kr_qmc(cfg, κs)
    kr_err = max_abserr(moments_kr, ref, κs)
    kr_time = @belapsed moments_kr_qmc($cfg, $κs) samples=kr_samples seconds=kr_seconds

    @info "config $(cfg.name): timing direct hcubature..."
    moments_hc = moments_hcubature(cfg, κs; rtol = 1e-6, atol_rel = 1e-6)
    hc_err = max_abserr(moments_hc, ref, κs)
    hc_time = @belapsed moments_hcubature($cfg, $κs;
                                          rtol = 1e-6, atol_rel = 1e-6) samples=hc_samples seconds=hc_seconds

    r = ConfigResult(cfg.name, cfg.n, M, kr_time, kr_err, hc_time, hc_err)
    speedup = r.hc_time / r.kr_time
    @info "config $(cfg.name): DONE  KR $(fmt_time(r.kr_time)) ($(fmt_err(r.kr_err)))  HC $(fmt_time(r.hc_time)) ($(fmt_err(r.hc_err)))  speedup $(fmt_speedup(speedup))"
    return r
end

# ----------------------------------------------------------------------
# Main: run + print table.
# ----------------------------------------------------------------------

function main()
    println("\n", "="^80)
    println("Moment-table benchmark for the section 4 / tab:kr-bench")
    println("="^80)

    results = ConfigResult[]
    for cfg in CONFIGS
        @info "----- $(cfg.name): $(cfg.descr) -----"
        push!(results, run_config(cfg))
    end

    println()
    @printf("%-6s | %3s | %4s | %-23s | %-23s | %-8s\n",
            "Cfg", "n", "M", "KR + Genz–Bretz QMC", "Direct hcubature", "Speedup")
    @printf("%-6s | %3s | %4s | %-23s | %-23s | %-8s\n",
            "", "", "", "time (s) / max abs err", "time (s) / max abs err", "")
    println("-"^85)
    for r in results
        kr_s = @sprintf("%.3e s / %s", r.kr_time, isnan(r.kr_err) ? "  --  " : @sprintf("%.2e", r.kr_err))
        if r.hc_time === nothing
            @printf("%-6s | %3d | %4d | %-23s | %-23s | %-8s\n",
                    r.name, r.n, r.M, kr_s, "  (skipped)", "  --")
        else
            speedup = r.hc_time / r.kr_time
            hc_s = @sprintf("%.3e s / %.2e", r.hc_time, r.hc_err)
            @printf("%-6s | %3d | %4d | %s   | %s | %6.1fx\n",
                    r.name, r.n, r.M, kr_s, hc_s, speedup)
        end
    end

    println()
    println("LaTeX table rows (paste into tab:kr-bench):")
    for r in results
        kr_err_str = isnan(r.kr_err) ? "--" : fmt_err(r.kr_err)
        if r.hc_time === nothing
            @printf("%s & %d & %d & %s & %s & -- & -- & -- \\\\\n",
                    r.name, r.n, r.M, fmt_time(r.kr_time), kr_err_str)
        else
            speedup = r.hc_time / r.kr_time
            @printf("%s & %d & %d & %s & %s & %s & %s & %s \\\\\n",
                    r.name, r.n, r.M,
                    fmt_time(r.kr_time), kr_err_str,
                    fmt_time(r.hc_time), fmt_err(r.hc_err),
                    fmt_speedup(speedup))
        end
    end

    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
