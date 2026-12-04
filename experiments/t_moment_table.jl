#=
t_moment_table.jl

Student-t counterpart of moment_table.jl. For each configuration of
moment_table.jl, the truncated t_7 (the order-4 table needed by the
gradient when fitting a t_5) with the example's (μ, Σ, A) (Σ as the
scale matrix), compute every moment one gradient needs (Corollary 1(b) of
the paper): the primitive moments {m^(κ) : |κ| ≤ 4} of t_7, and the
moments of order ≤ 2 of its helper law t_5(μ, 7Σ/5), which the
recursion computes along the way (the helper of t_{ν+2}(μ, νΣ/(ν+2)) is
t_ν(μ, Σ)). Both sets are computed via
    (a) the t recursion (TruncatedMvT) on the package's base case:
        Genz–Bretz QMC from AdditionalDistributions.jl at n ≥ 3
        (4·10^4 samples per probability), adaptive cubature at n = 2;
    (b) direct adaptive cubature on each moment integral (hcubature_inf,
        rtol = 1e-6, and absolute tolerance 1e-6·P(A) on the scale of the
        moments).
Each example is standardised as in the paper (Section 2) and in
moment_table.jl: with m and D the truncated mean and standard deviations
of X ~ t_7(μ, Σ) on A, Z = D⁻¹(X − m) is t_7(D⁻¹(μ − m), D⁻¹ΣD⁻¹)
truncated to D⁻¹(A − m). The error column is the maximum absolute error
of the conditional moments E[Z^κ | Z ∈ Aᶻ], 1 ≤ |κ| ≤ 4 of t_7 and
1 ≤ |κ| ≤ 2 of the helper, all on about the same unit scale; the two
parts are also printed separately.
The reference is adaptive cubature at rtol = 1e-9 after mapping infinite
coordinates to [0, 1) by x = a + t/(1-t) (resp. b - t/(1-t)) — clipping
at μ ± 10σ, as done for the normal, would bias heavy-tailed t moments.

Run from the repository root:
    OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/t_moment_table.jl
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

BLAS.set_num_threads(1)

# The order-4 table the moment-matching gradient of a t_ν law consumes is that
# of t_{ν+2}; we benchmark t_7, the law needed when fitting a t_5.
const NU = 7.0
const SEED = 20261015

struct Cfg
    name::String
    μ::Vector{Float64}
    Σ::Matrix{Float64}
    a::Vector{Float64}
    b::Vector{Float64}
    single_κ::Union{Nothing,Vector{Int}}
end
function bundled(name, n, idx; single_κ = nothing)
    ex = get_example(n = n, index = idx)
    μ, Σ = collect(Float64, ex.μ), Matrix{Float64}(ex.Σ)
    a, b = collect(Float64, ex.a), collect(Float64, ex.b)
    # Standardise by the example's own truncated mean and standard deviations
    # (any fixed (m, D) defines the coordinates; these come from the seeded
    # recursion).
    set_kr_base_backend!(:mvnormalcdf); set_kr_base_rng!(MersenneTwister(SEED))
    d = TruncatedMvT(NU, μ, Σ, a, b)
    m = Vector{Float64}(mean(d)); D = sqrt.(diag(Matrix(cov(d))))
    Σᶻ = Σ ./ (D * D'); Σᶻ = (Σᶻ + Σᶻ') / 2
    return Cfg(name, (μ - m) ./ D, Σᶻ, (a - m) ./ D, (b - m) ./ D, single_κ)
end

# Every test example with n ≤ 4 (the paper's appendix of test problems), so that no selection is made.
const CONFIGS = [
    bundled("2.1", 2, 1), bundled("2.2", 2, 2), bundled("2.3", 2, 3),
    bundled("2.4", 2, 4), bundled("2.5", 2, 5),
    bundled("3.1", 3, 1), bundled("3.2", 3, 2), bundled("3.3", 3, 3),
    bundled("3.4", 3, 4), bundled("3.5", 3, 5),
    bundled("4.1", 4, 1),
]

function multiindices(n, L)
    out = Vector{Vector{Int}}()
    rec(p, r) = length(p) == n - 1 ? push!(out, vcat(p, r)) :
                foreach(k -> rec(vcat(p, k), r - k), 0:r)
    for t in 0:L
        n == 1 ? push!(out, [t]) : rec(Int[], t)
    end
    out
end

function moments_recursion(c::Cfg, κs, κh)
    set_kr_base_backend!(:mvnormalcdf)
    set_kr_base_rng!(MersenneTwister(SEED))
    d = TruncatedMvT(NU, c.μ, c.Σ, c.a, c.b; max_moment_levels = 4)
    root = Dict(κ => raw_moment(d, κ) for κ in κs)
    return root, Dict(κ => raw_moment(d.state.helper, κ) for κ in κh)
end

# The helper law t_5(μ, 7Σ/5) of the recursion's root, as the package builds it.
function helper_dist(c::Cfg)
    d = TruncatedMvT(NU, c.μ, c.Σ, c.a, c.b; max_moment_levels = 4)
    h = d.state.helper.d
    @assert h.df == NU - 2 && h.Σ ≈ (NU / (NU - 2)) .* c.Σ
    return h
end

# Absolute tolerance on the scale of the moments, atol = rtol·P(A), since
# some moments of the standardised law vanish (see moment_table.jl).
function moments_direct(D, c::Cfg, κs; rtol = 1e-6)
    f(κ, atol) = hcubature_inf(x -> prod(x[i]^κ[i] for i in eachindex(κ)) * pdf(D, x),
                               c.a, c.b; rtol = rtol, atol = atol, maxevals = 10^7)[1]
    z = zeros(Int, length(c.μ)); p = f(z, 0.0)
    return Dict(κ => (κ == z ? p : f(κ, rtol * p)) for κ in κs)
end

function moments_reference(D, c::Cfg, κs)
    n = length(c.μ)
    function mom(κ, atol)
        g(t) = begin
            x = similar(t); J = 1.0
            for i in 1:n
                lo, hi = c.a[i], c.b[i]
                if isfinite(lo) && isfinite(hi)
                    x[i] = lo + (hi - lo) * t[i]; J *= hi - lo
                elseif isfinite(lo)
                    x[i] = lo + t[i] / (1 - t[i]); J /= (1 - t[i])^2
                elseif isfinite(hi)
                    x[i] = hi - t[i] / (1 - t[i]); J /= (1 - t[i])^2
                else
                    s = 2t[i] - 1; x[i] = s / (1 - s^2); J *= 2 * (1 + s^2) / (1 - s^2)^2
                end
            end
            isfinite(J) || return 0.0     # cells at the end of the mapped range
            v = prod(x[i]^κ[i] for i in 1:n) * pdf(D, x) * J
            isfinite(v) ? v : 0.0
        end
        hcubature(g, zeros(n), ones(n); rtol = 1e-9, atol = atol, maxevals = 5 * 10^7)[1]
    end
    z = zeros(Int, n); p = mom(z, 0.0)
    return Dict(κ => (κ == z ? p : mom(κ, 1e-10 * p)) for κ in κs)
end

# Max absolute error of the conditional moments m^(κ)/m^(0), 1 ≤ |κ| ≤ 4.
function maxabs(A, R, κs)
    z = zeros(Int, length(first(κs)))
    return maximum(abs(A[κ] / A[z] - R[κ] / R[z]) for κ in κs if sum(κ) ≥ 1)
end

fmt_time(t) = t < 1e-3 ? @sprintf("\$%.0f\$\\,\\textmu s", t * 1e6) :
              t < 1.0  ? @sprintf("\$%.1f\$\\,ms", t * 1e3) : @sprintf("\$%.2f\$\\,s", t)
fmt_err(e) = replace(@sprintf("\$%.1e\$", e), r"e-0?(\d+)" => s"\\mathrm{e}\\text{-}\1")

function main()
    latex = String[]
    @printf("%-4s %2s %4s %12s %10s %12s %10s %8s\n", "Cfg", "n", "M", "recursion", "abs.err",
            "cubature", "abs.err", "speedup")
    parts = String[]
    for c in CONFIGS
        n = length(c.μ)
        κs = c.single_κ === nothing ? multiindices(n, 4) : [c.single_κ]
        κh = multiindices(n, 2)
        D, H = MvTDist(NU, c.μ, c.Σ), helper_dist(c)
        ref, refh = moments_reference(D, c, κs), moments_reference(H, c, κh)
        mr, mh = moments_recursion(c, κs, κh)
        er4, er2 = maxabs(mr, ref, κs), maxabs(mh, refh, κh)
        tr = @belapsed moments_recursion($c, $κs, $κh) samples = 5 seconds = 30
        direct() = (moments_direct(D, c, κs), moments_direct(H, c, κh))
        md, mdh = direct()
        ed4, ed2 = maxabs(md, ref, κs), maxabs(mdh, refh, κh)
        td = @belapsed $direct() samples = 2 seconds = 60
        M = length(κs) + length(κh)
        er, ed = max(er4, er2), max(ed4, ed2)
        @printf("%-4s %2d %4d %12.3e %10.1e %12.3e %10.1e %8.0f\n", c.name, n, M,
                tr, er, td, ed, td / tr)
        flush(stdout)
        push!(parts, @sprintf("%-4s  t_7 order ≤ 4: rec %.1e, cub %.1e;  helper t_5 order ≤ 2: rec %.1e, cub %.1e",
                              c.name, er4, ed4, er2, ed2))
        push!(latex, @sprintf("%s & %d & %3d & %s & %s && %s & %s & \$%.0f\\times\$ \\\\",
                              c.name, n, M, fmt_time(tr), fmt_err(er),
                              fmt_time(td), fmt_err(ed), td / tr))
    end
    println("\nErrors by part (max abs. err. of the conditional moments):")
    foreach(println, parts)
    println("\nLaTeX rows:")
    foreach(println, latex)
end

main()
