#=
state_counts.jl

Number of states (box probabilities) that the recursion evaluates to
compute all moments up to order 4, for the normal and the Student-t_7,
on every test example with n ≤ 4 (the rows of the paper's moment benchmark table).

States are counted as the package builds them, keeping only those the
recursion reaches: a face at an infinite end has a vanishing density
factor, so its sub-recursion is never evaluated. On a bounded box the
counts are those of the state-count formula of Section 4 (K = 4),
which the script checks. The count depends only on which ends are
finite, not on μ or Σ. No timings; runs in seconds.

Run from the repository root:
    julia --project=experiments experiments/state_counts.jl
=#

using Pkg
Pkg.activate(@__DIR__)

using TruncatedDistributions
using Distributions
using Printf
using LinearAlgebra

const TD = TruncatedDistributions
const NU = 7.0
const K = 4
const ROWS = [("2.1", 2, 1), ("2.2", 2, 2), ("2.3", 2, 3), ("2.4", 2, 4), ("2.5", 2, 5),
              ("3.1", 3, 1), ("3.2", 3, 2), ("3.3", 3, 3), ("3.4", 3, 4), ("3.5", 3, 5),
              ("4.1", 4, 1)]

# States reached from the root, following a face only at a finite end;
# returns (total, number of dimension ≥ 3).
function reached(root)
    seen = Base.IdSet{Any}()
    stack = Any[root]
    while !isempty(stack)
        s = pop!(stack)
        s in seen && continue
        push!(seen, s)
        hasproperty(s, :helper) && s.helper !== nothing && push!(stack, s.helper)
        for j in eachindex(s.children_a)
            isfinite(s.r.a[j]) && push!(stack, s.children_a[j])
            isfinite(s.r.b[j]) && push!(stack, s.children_b[j])
        end
    end
    return length(seen), count(s -> s.n ≥ 3, seen)
end

# State-count formula of the paper (bounded box).
formula_normal(n) = sum(binomial(n, d) * 2^d for d in 0:min(K, n - 1))
formula_t(n) = sum(binomial(n, d) * 2^d * (fld(K - d, 2) + 1) for d in 0:min(K, n - 1))

function counts(μ, Σ, a, b)
    r = TD.BoxTruncationRegion(a, b)
    sN = TD.BoxTruncatedMvNormalRecursiveMomentsState(MvNormal(μ, TD.PDMat(Σ)), r, K)
    sT = TD.BoxTruncatedMvTRecursiveMomentsState(NU, μ, Σ, r, K)
    return reached(sN), reached(sT)
end

# Check against the formula on bounded boxes.
for n in 2:6
    (cN, _), (cT, _) = counts(zeros(n), Matrix(1.0I(n)), fill(-1.0, n), fill(1.0, n))
    @assert cN == formula_normal(n) "normal n=$n: $cN vs $(formula_normal(n))"
    @assert cT == formula_t(n) "t n=$n: $cT vs $(formula_t(n))"
end
println("bounded-box counts match the formula for n = 2, …, 6")

println(@sprintf("%-5s %3s %-10s %8s %8s %8s %8s", "ex.", "n", "infinite", "normal", "(≥3-dim)", "t_7", "(≥3-dim)"))
for (id, n, idx) in ROWS
    ex = get_example(n = n, index = idx)
    a = collect(Float64, ex.a); b = collect(Float64, ex.b)
    (cN, qN), (cT, qT) = counts(collect(Float64, ex.μ), Matrix{Float64}(ex.Σ), a, b)
    ninf = count(isinf, a) + count(isinf, b)
    println(@sprintf("%-5s %3d %-10d %8d %8d %8d %8d", id, n, ninf, cN, qN, cT, qT))
end
