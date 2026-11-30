#=
tmvtnorm_adapter.jl

The R package tmvtnorm as a moment matcher on the targets of the fit
tables (rows 2.1–5.2, the same rounded (μ̂, Σ̂) as fit_table.jl). For the
truncated normal the maximum-likelihood estimate depends on the data only
through the sample mean and (1/N) covariance, so tmvtnorm_adapter.R feeds
mle.tmvnorm and gmm.tmvnorm a small pseudo-data set inside the box whose
sample moments equal the target exactly, started from (μ̂, Σ̂) as in the fit
tables. Each estimate is then scored by the moment-matching loss of the fit
tables (γ = 1) with an accurate common evaluator (Kan–Robotti on an
adaptive-cubature base case).

Run from the repository root (needs R with tmvtnorm on the PATH):
    OPENBLAS_NUM_THREADS=1 julia --project=experiments experiments/tmvtnorm_adapter.jl
=#

using Pkg
Pkg.activate(@__DIR__)

using TruncatedDistributions
using DelimitedFiles
using LinearAlgebra
using Printf

BLAS.set_num_threads(1)

const OUTDIR = joinpath(@__DIR__, "results", "tmvtnorm_adapter")
const PANEL = [("2.1", 2, 1), ("2.2", 2, 2), ("2.3", 2, 3), ("2.4", 2, 4), ("2.5", 2, 5),
               ("3.1", 3, 1), ("3.2", 3, 2), ("3.3", 3, 3), ("3.4", 3, 4), ("3.5", 3, 5),
               ("4.1", 4, 1),
               ("5.1", 5, 1), ("5.2", 5, 2), ("5.3", 5, 3), ("5.4", 5, 4),
               ("6.1", 6, 1), ("6.2", 6, 2),
               ("7.1", 7, 1), ("7.2", 7, 2), ("8.1", 8, 1), ("8.2", 8, 2), ("8.3", 8, 3)]
# ROWS (comma-separated ids) restricts a run to those rows.
const ROWSEL = filter(!isempty, split(get(ENV, "ROWS", ""), ","))
selected(id) = isempty(ROWSEL) || id in ROWSEL

joinnum(v) = join((isinf(x) ? (x > 0 ? "Inf" : "-Inf") : repr(x) for x in v), ";")

# Targets exactly as in fit_table.jl: Kan–Robotti moments rounded to 2 decimals.
function targets(n, idx)
    ex = get_example(n = n, index = idx)
    set_kr_base_backend!(:mvnormalcdf)
    set_kr_base_rng!(TruncatedDistributions.Random.MersenneTwister(20260706))
    a = collect(Float64, ex.a); b = collect(Float64, ex.b)
    d = RecursiveMomentsBoxTruncatedMvNormal(collect(Float64, ex.μ),
            TruncatedDistributions.PDMat(Matrix{Float64}(ex.Σ)), a, b; max_moment_levels = 2)
    m0 = raw_moment_from_indices(d, Int[])
    m1 = [raw_moment_from_indices(d, [i]) for i in 1:n] ./ m0
    m2 = [raw_moment_from_indices(d, [i, j]) for i in 1:n, j in 1:n] ./ m0
    return round.(m1; digits = 2), round.(m2 .- m1 * m1'; digits = 2), a, b
end

# Common evaluator: cubature base case up to n = 4; Genz–Bretz QMC (seeded)
# beyond, where cubature in the base case is too slow.
function moments_accurate(μ, Σ, a, b)
    prev = set_kr_base_backend!(length(μ) <= 4 ? :hcubature : :mvnormalcdf)
    set_kr_base_rng!(TruncatedDistributions.Random.MersenneTwister(1))
    try
        Σs = 0.5 .* (Σ .+ Σ')
        d = RecursiveMomentsBoxTruncatedMvNormal(μ, TruncatedDistributions.PDMat(Σs), a, b;
                                                 max_moment_levels = 2)
        n = length(μ)
        m0 = raw_moment_from_indices(d, Int[])
        m1 = [raw_moment_from_indices(d, [i]) for i in 1:n]
        m2 = [raw_moment_from_indices(d, [i, j]) for i in 1:n, j in 1:n]
        μA = m1 ./ m0
        return μA, m2 ./ m0 .- μA * μA'
    finally
        set_kr_base_backend!(prev)
    end
end

function loss_gamma1(μ, Σ, a, b, μ̂, Σ̂)
    (any(isnan, μ) || any(isnan, Σ) || !isposdef(Symmetric(Σ))) && return NaN
    μA, ΣA = moments_accurate(μ, Σ, a, b)
    n = length(μ)
    # averaged Frobenius loss at γ = 1, as in the package
    return 0.5 * (sum(abs2, μA .- μ̂) / n + sum(abs2, ΣA .- Σ̂) / n^2)
end

function parse_r_coef(names, coefs, n)
    nm = split(names, ";")
    v = parse.(Float64, strip.(split(coefs, ";")))
    μ = fill(NaN, n); Σ = fill(NaN, n, n)
    for (k, s) in enumerate(nm)
        if startswith(s, "mu_")
            μ[parse(Int, s[4:end])] = v[k]
        elseif startswith(s, "sigma_")
            i, j = parse.(Int, split(s[7:end], "."))
            Σ[i, j] = Σ[j, i] = v[k]
        end
    end
    return μ, Σ
end

function main()
    mkpath(OUTDIR)
    tg = Dict{String,Any}()
    open(joinpath(OUTDIR, "targets.csv"), "w") do io
        println(io, "id,n,mu_hat,Sigma_hat,a,b")
        for (id, n, idx) in PANEL
            selected(id) || continue
            μ̂, Σ̂, a, b = targets(n, idx)
            tg[id] = (μ̂, Σ̂, a, b)
            println(io, join([id, n, joinnum(μ̂), joinnum(vec(permutedims(Σ̂))),
                              joinnum(a), joinnum(b)], ","))
        end
    end
    run(`Rscript $(joinpath(@__DIR__, "tmvtnorm_adapter.R")) $OUTDIR`)
    data, hdr = readdlm(joinpath(OUTDIR, "r_fits.csv"), ',', String; header = true)
    unq(s) = strip(s, '"')
    col = Dict(unq(h) => k for (k, h) in enumerate(vec(hdr)))
    println(@sprintf("%-5s %-12s %3s %-17s %9s %11s %5s", "ex.", "method", "N", "design",
                     "time (s)", "L (γ=1)", "conv"))
    latex = Dict{String,Vector{String}}()
    for r in eachrow(data)
        id = string(unq(r[col["id"]])); n = length(tg[id][1])
        method = unq(r[col["method"]]) == "mle" ? "mle.tmvnorm" : "gmm.tmvnorm"
        status = unq(r[col["status"]])
        t = status == "ok" ? parse(Float64, unq(r[col["time"]])) : NaN
        L = NaN
        if status == "ok"
            μ, Σ = parse_r_coef(unq(r[col["names"]]), unq(r[col["coef"]]), n)
            # scored by the package's loss, on the standardised problem
            st, μ̃ᶻ, R̃, aᶻ, bᶻ = standardise(tg[id][1], tg[id][2], tg[id][3], tg[id][4])
            μᶻ, Σᶻ = standardise_params(st, μ, Σ)
            L = loss_gamma1(μᶻ, Σᶻ, aᶻ, bᶻ, μ̃ᶻ, R̃)
        end
        println(@sprintf("%-5s %-12s %3s %-17s %9.2f %11.1e %5s", id, method,
                         unq(r[col["N"]]), unq(r[col["design"]]), t, L,
                         unq(r[col["convergence"]])))
        push!(get!(latex, id, String[]), isnan(t) ? "--" : @sprintf("%.2f / %.1e", t, L))
    end
    println("\nCells (mle, gmm) per row:")
    for (id, _, _) in PANEL
        selected(id) || continue
        println(id, " & ", join(latex[id], " & "))
    end
end

main()
