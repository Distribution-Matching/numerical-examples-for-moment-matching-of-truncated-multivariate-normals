#=
fit_tables_latex.jl

Regenerates the bodies of the paper's Tables 5 and 6 (normal and t fits).

Reads the dated outputs of fit_table_closed.jl (NEWUOA and our method),
fit_table.jl A (L-BFGS with FD and AD gradients, n ≤ 4),
tmvtnorm_adapter.jl (mle.tmvnorm, gmm.tmvnorm), and t_fit_table.jl, and
rewrites the rows between \midrule and \bottomrule of tab_normal_fit.tex
and tab_t_fit.tex, keeping the header and caption.

Cells: wall-clock in seconds; where the loss target L < 1e-4 is missed, the
terminal loss follows in parentheses. Bold marks the fastest method that
reaches the target. Speedup: the time of the fastest other method that
reaches the target over the faster of our two starts ("--" where no other
method reaches it).

Losses are printed to two digits, so a run that stopped on the target
(L-BFGS: f < 1e-4, NEWUOA: f ≤ 1e-4) can print as 1.0e-04. A printed loss
of 1.0e-04 counts as reached when the run ended before the 60 s cap.

Needs only the standard library. Run from the repository root:
    julia experiments/fit_tables_latex.jl DATE <paper>/sections
=#

using Printf

const RES = joinpath(@__DIR__, "results")
const DATE = ARGS[1]
const SECTIONS = ARGS[2]
const CAP = 60.0

const Cell = Union{Nothing, Tuple{Float64, Float64}}     # (time, loss)

function cell(s)::Cell
    s = strip(s)
    s in ("--", "") && return nothing
    t, L = split(s, "/")
    return (parse(Float64, t), parse(Float64, L))
end

cells_in(s) = [cell(m.match) for m in eachmatch(r"[\d.]+ / [\d.e+-]+|--", s)]

reached(c::Cell) = c !== nothing && (c[2] < 1e-4 || (c[2] < 1.05e-4 && c[1] < CAP - 1))

# Times: two significant digits below 1 s (0.0029, 0.21), then 2.41, 24.6, 164.
function ftime(t)
    if t < 1
        d = 1 - floor(Int, log10(t))
        return Printf.format(Printf.Format("%.$(d)f"), round(t; sigdigits = 2))
    end
    t < 10 && return @sprintf("%.2f", t)
    t < 100 && return @sprintf("%.1f", t)
    return @sprintf("%.0f", t)
end

function floss(L)
    m, e = split(@sprintf("%.1e", L), "e")
    return "\$$(m)\\mathrm{e}\\text{-}$(-parse(Int, e))\$"
end

function fcell(c::Cell, best; timeout = false)
    c === nothing && return timeout ? "\$>60\$" : "--"
    t, L = c
    s = ftime(t)
    reached(c) || return "$s ($(floss(L)))"
    return t == best ? "\\textbf{$s}" : s
end

fspeed(x) = x === nothing ? "--" :
            x < 9.95 ? @sprintf("\$%.1f\\times\$", x) : @sprintf("\$%.0f\\times\$", x)

times(cs) = [c[1] for c in cs if reached(c)]

# Best time overall, and the speedup of ours (the last `nours` cells).
function best_and_speedup(cells, nours)
    ok = times(cells)
    others, ours = times(cells[1:end-nours]), times(cells[end-nours+1:end])
    sp = isempty(others) || isempty(ours) ? nothing : minimum(others) / minimum(ours)
    return (isempty(ok) ? nothing : minimum(ok)), sp
end

function replace_body(path, lines)
    t = read(path, String)
    head, rest = split(t, "\\midrule\n"; limit = 2)
    _, tail = split(rest, "\\bottomrule"; limit = 2)
    write(path, head * "\\midrule\n" * join(lines, "\n") * "\n\\bottomrule" * tail)
end

file(name) = joinpath(RES, "$(name)_$(DATE).txt")

# ------------------------------------------------------------------ normal
closed = Dict{String, Vector{Cell}}()
for line in eachline(file("fit_table_closed"))
    m = match(r"^(\d\.\d)\s+[\d.]+\s+(.*)$", line)
    m === nothing || (closed[m[1]] = cells_in(m[2]))
end
bench = Dict{String, Vector{Cell}}()
for line in eachline(file("fit_bench_A"))
    if occursin("&", line) && isdigit(first(line))
        f = strip.(split(rstrip(line, [' ', '\\']), "&"))
        bench[f[1]] = [cell(f[4]), cell(f[5])]
    end
end
adapter = Dict{String, Vector{Cell}}()
let on = false
    for line in eachline(file("tmvtnorm_adapter"))
        startswith(line, "Cells") && (on = true; continue)
        if on && occursin("&", line)
            f = strip.(split(line, "&"))
            adapter[f[1]] = [cell(f[2]), cell(f[3])]
        end
    end
end

lines = String[]
prev_n = 0
for id in sort(collect(keys(closed)); by = r -> parse.(Int, split(r, ".")))
    nw, naive, warm = closed[id]
    fd, ad = get(bench, id, Cell[nothing, nothing])
    mle, gmm = adapter[id]
    best, sp = best_and_speedup([fd, ad, nw, mle, gmm, naive, warm], 2)
    # "--" means not run (FD and AD from n = 5) or over the 60 s cap (tmvtnorm).
    strs = [fcell(fd, best), fcell(ad, best), fcell(nw, best),
            fcell(mle, best; timeout = true), fcell(gmm, best; timeout = true),
            fcell(naive, best), fcell(warm, best)]
    n = parse(Int, split(id, ".")[1])
    prev_n != 0 && n != prev_n && n <= 6 && push!(lines, "\\midrule")
    global prev_n = n
    push!(lines, "$id & " * join(strs, " & ") * " & $(fspeed(sp)) \\\\")
    println(id, "  speedup ", fspeed(sp))
end
replace_body(joinpath(SECTIONS, "tab_normal_fit.tex"), lines)

# ------------------------------------------------------------------ t
lines = String[]
prev = ("", 0)
for line in eachline(file("t_fit_table"))
    m = match(r"^(\d\.\d)\s+([\d.]+)\s+[\d.]+\s+(.*)$", line)
    m === nothing && continue
    id, ν, cells = m[1], round(Int, parse(Float64, m[2])), cells_in(m[3])
    length(cells) == 5 || error("row $id, ν = $ν: expected 5 cells, got $cells")
    best, sp = best_and_speedup(cells, 2)
    if prev[2] != 0
        ν != prev[2] ? push!(lines, "\\midrule[\\heavyrulewidth]") :
        id[1] != prev[1][1] && push!(lines, "\\midrule")
    end
    global prev = (id, ν)
    push!(lines, "$id & $ν & " * join(fcell.(cells, best), " & ") * " & $(fspeed(sp)) \\\\")
    println(id, " ν=", ν, "  speedup ", fspeed(sp))
end
replace_body(joinpath(SECTIONS, "tab_t_fit.tex"), lines)
