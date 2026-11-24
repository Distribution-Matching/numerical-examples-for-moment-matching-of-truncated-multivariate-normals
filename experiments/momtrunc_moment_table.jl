#=
momtrunc_moment_table.jl

TruncatedDistributions.jl against the R package MomTrunc (Galarza et al.)
on the moment tables of the paper's moment-cost table (moment_table.jl for
the normal, t_moment_table.jl for the t_7). Both packages implement the same
recursion (Kan–Robotti for the normal, Galarza et al. 2021 for the t), so
this compares implementations, not methods.

For each example (2.1, 2.4, 3.1, 3.3, and the single κ = (1,1,1,1) at
n = 4, as in the paper table, plus the full order-4 table at n = 4, row
"4.1-all") and each law:
    (a) TruncatedDistributions.jl, with exactly the settings of
        moment_table.jl / t_moment_table.jl, timed in this session;
    (b) MomTrunc::momentsTMD, timed by momtrunc_moment_table.R, by the
        fastest of three call strategies (one call per κ, one call per
        maximal κ, a single grid call; see the R script).
Errors are maximum relative errors of the truncated (conditional) moments
E[X^κ | X ∈ A], |κ| ≥ 1, against the cubature references of the two
paper scripts (normal: rtol 1e-8, infinite faces clipped at μ ± 10σ;
t: rtol 1e-9, infinite faces mapped to a bounded interval).

The MomTrunc time covers the M − 1 moments with |κ| ≥ 1 (momentsTMD
returns conditional moments and does not return the box probability); the
Julia time covers all M, including m^(0).

Run from the repository root (needs R with MomTrunc and microbenchmark):
    OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/momtrunc_moment_table.jl
Set REUSE_R=1 to re-score the saved R output without re-running R.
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

const OUTDIR = joinpath(@__DIR__, "results", "momtrunc")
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
bundled(name, n, idx; single_κ = nothing) = (ex = get_example(n = n, index = idx);
    Cfg(name, collect(Float64, ex.μ), Matrix{Float64}(ex.Σ), collect(Float64, ex.a),
        collect(Float64, ex.b), single_κ))

const CONFIGS = [
    bundled("2.1", 2, 1), bundled("2.4", 2, 4),
    bundled("3.1", 3, 1), bundled("3.3", 3, 3),
    bundled("4.1", 4, 1; single_κ = [1, 1, 1, 1]),
    # The full order-4 table at n = 4, which the paper table does not time
    # (direct cubature of it is prohibitive) but which is the like-for-like
    # comparison: TruncatedDistributions.jl evaluates the whole table even
    # for the single moment above.
    bundled("4.1-all", 4, 1),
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

# The κ list of a configuration. For the single-κ row the box probability
# is added, since a conditional moment needs it.
kappas(c::Cfg) = c.single_κ === nothing ? multiindices(length(c.μ), 4) :
                 [zeros(Int, length(c.μ)), c.single_κ]

# Rows named "*-all" have no cubature reference (prohibitive at n = 4).
has_reference(c::Cfg) = !endswith(c.name, "-all")

# ---------------------------------------------------------------- (a) Julia
# Settings exactly as moment_table.jl (normal) and t_moment_table.jl (t).

function julia_normal(c::Cfg, κs)
    set_kr_base_backend!(:mvnormalcdf)
    d = TruncatedMvNormal(c.μ, c.Σ, c.a, c.b; max_moment_levels = 4)
    return Dict(κ => raw_moment(d, κ) for κ in κs)
end

function julia_t(c::Cfg, κs)
    set_kr_base_backend!(:mvnormalcdf)
    set_kr_base_rng!(MersenneTwister(SEED))
    d = TruncatedMvT(NU, c.μ, c.Σ, c.a, c.b; max_moment_levels = 4)
    return Dict(κ => raw_moment(d, κ) for κ in κs)
end

# ------------------------------------------------------------- references

function ref_normal(c::Cfg, κs)
    n = length(c.μ); D = MvNormal(c.μ, c.Σ)
    a = [isinf(c.a[i]) ? c.μ[i] - 10sqrt(c.Σ[i, i]) : c.a[i] for i in 1:n]
    b = [isinf(c.b[i]) ? c.μ[i] + 10sqrt(c.Σ[i, i]) : c.b[i] for i in 1:n]
    mom(κ) = hcubature(x -> prod(x[i]^κ[i] for i in 1:n) * pdf(D, x), a, b;
                       rtol = 1e-8, atol = 1e-12, maxevals = 50_000_000)[1]
    return Dict(κ => mom(κ) for κ in κs)
end

function ref_t(c::Cfg, κs)
    D = MvTDist(NU, c.μ, c.Σ); n = length(c.μ)
    function mom(κ)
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
            isfinite(J) || return 0.0
            v = prod(x[i]^κ[i] for i in 1:n) * pdf(D, x) * J
            isfinite(v) ? v : 0.0
        end
        hcubature(g, zeros(n), ones(n); rtol = 1e-9, maxevals = 5 * 10^7)[1]
    end
    return Dict(κ => mom(κ) for κ in κs)
end

# Max relative error of the conditional moments E[X^κ | A], |κ| ≥ 1.
function maxrel_conditional(vals::Dict, ref::Dict, κs; conditional_input = false)
    z = zeros(Int, length(first(κs)))
    err = 0.0
    for κ in κs
        sum(κ) == 0 && continue
        r = ref[κ] / ref[z]
        v = conditional_input ? vals[κ] : vals[κ] / vals[z]
        err = max(err, abs(v - r) / max(abs(r), 1e-15))
    end
    return err
end

# ------------------------------------------------------------------ R I/O

fmtnum(x) = isinf(x) ? (x > 0 ? "Inf" : "-Inf") : repr(x)
joinnum(v) = join((fmtnum(x) for x in v), ";")
tag(c::Cfg, law) = "$(c.name)_$(law)"

function write_config(c::Cfg, law, κs)
    open(joinpath(OUTDIR, "cfg_$(tag(c, law)).txt"), "w") do io
        println(io, law); println(io, law == "t" ? NU : 0.0)
        println(io, joinnum(c.μ)); println(io, joinnum(vec(permutedims(c.Σ))))
        println(io, joinnum(c.a)); println(io, joinnum(c.b))
    end
    open(joinpath(OUTDIR, "kappa_$(tag(c, law)).txt"), "w") do io
        foreach(κ -> println(io, join(κ, ";")), κs)
    end
end

function read_r(c::Cfg, law)
    L = readlines(joinpath(OUTDIR, "momtrunc_$(tag(c, law)).txt"))
    times = Dict{String,Float64}()
    for kv in split(L[1], ";")[2:end]
        k, v = split(kv, "="); times[k] = v == "NA" ? NaN : parse(Float64, v)
    end
    best = split(L[2], ";")[2]
    vals = Dict{Vector{Int},Float64}()
    for l in L[3:end]
        k, v = split(l, ";")
        vals[parse.(Int, split(k, ","))] = parse(Float64, v)
    end
    return times, String(best), vals
end

# ----------------------------------------------------------------- output

fmt_time(t) = isnan(t) ? "--" :
              t < 1e-3 ? @sprintf("\$%.0f\$\\,\\textmu s", t * 1e6) :
              t < 1.0  ? @sprintf("\$%.1f\$\\,ms", t * 1e3) : @sprintf("\$%.2f\$\\,s", t)
fmt_err(e) = isnan(e) ? "--" : replace(@sprintf("\$%.1e\$", e), r"e-0?(\d+)" => s"\\mathrm{e}\\text{-}\1")
fmt_ratio(r) = r < 10 ? @sprintf("\$%.1f\\times\$", r) : @sprintf("\$%.0f\\times\$", r)

function main()
    mkpath(OUTDIR)
    reuse = get(ENV, "REUSE_R", "0") == "1"
    laws = [("normal", julia_normal, ref_normal), ("t", julia_t, ref_t)]

    jl = Dict{String,Tuple{Float64,Float64}}()   # tag => (time, err)
    refs = Dict{String,Any}()
    jvals = Dict{String,Dict}()
    for (law, jfun, rfun) in laws, c in CONFIGS
        κs = kappas(c); t = tag(c, law)
        write_config(c, law, κs)
        vals = jfun(c, κs); jvals[t] = vals
        if has_reference(c)
            @info "$t: reference ($(length(κs)) moments)"
            refs[t] = rfun(c, κs)
            err = maxrel_conditional(vals, refs[t], κs)
        else
            refs[t] = nothing; err = NaN
        end
        tm = @belapsed $jfun($c, $κs) samples = 5 seconds = 30
        jl[t] = (tm, err)
        @info @sprintf("%s: Julia %.3e s, max rel err %.1e", t, tm, err)
    end

    if !reuse
        @info "running MomTrunc (R)"
        run(`Rscript $(joinpath(@__DIR__, "momtrunc_moment_table.R")) $OUTDIR`)
    end

    println()
    @printf("%-6s %-7s %2s %4s | %11s %8s | %11s %11s %11s %-8s %8s | %8s %9s\n",
            "law", "ex.", "n", "M", "Julia", "rel.err", "R percall", "R maximal",
            "R grid", "R best", "rel.err", "R/Julia", "Jl vs R")
    println("-"^131)
    latex = String[]
    for (law, _, _) in laws, c in CONFIGS
        t = tag(c, law); n = length(c.μ); κs = kappas(c)
        M = c.single_κ === nothing ? length(κs) : 1
        times, best, rvals = read_r(c, law)
        rerr = refs[t] === nothing ? NaN :
               maxrel_conditional(rvals, refs[t], κs; conditional_input = true)
        # Agreement of the two packages (max relative difference of the
        # conditional moments); the only accuracy check on rows without a
        # cubature reference.
        z = zeros(Int, n)
        agree = maximum(abs(jvals[t][κ] / jvals[t][z] - rvals[κ]) / max(abs(rvals[κ]), 1e-15)
                        for κ in κs if sum(κ) > 0)
        rt = times[best]
        (jt, jerr) = jl[t]
        @printf("%-6s %-7s %2d %4d | %11.3e %8.1e | %11.3e %11.3e %11.3e %-8s %8.1e | %8.1f %9.1e\n",
                law == "t" ? "t_7" : law, c.name, n, M, jt, jerr,
                get(times, "percall", NaN), get(times, "maximal", NaN),
                get(times, "grid", NaN), best, rerr, rt / jt, agree)
        push!(latex, @sprintf("%s & %s & %d & %3d & %s & %s && %s & %s & %s \\\\",
                              law == "t" ? "\$t_7\$" : "normal", c.name, n, M,
                              fmt_time(jt), fmt_err(jerr), fmt_time(rt), fmt_err(rerr),
                              fmt_ratio(rt / jt)))
    end
    println("\nLaTeX rows (law & ex. & n & M & Julia time & err && MomTrunc time & err & ratio):")
    foreach(println, latex)
end

main()
