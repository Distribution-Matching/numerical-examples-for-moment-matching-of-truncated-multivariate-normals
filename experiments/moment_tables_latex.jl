#=
moment_tables_latex.jl

Regenerates the body of the paper's moment-cost table (tab_moment_bench.tex)
from the dated outputs of moment_table.jl (normal) and t_moment_table.jl
(Student-t_7), and the state counts of state_counts.jl, keeping the
header and caption.

Needs only the standard library. Run from the repository root:
    julia experiments/moment_tables_latex.jl DATE <paper>/sections STATES_DATE
=#

using Printf

const RES = joinpath(@__DIR__, "results")
const DATE = ARGS[1]
const SECTIONS = ARGS[2]
const STATES_DATE = ARGS[3]

# state_counts.jl: "3.1     3 0                19        1       39        3"
const STATES = Dict{String, Tuple{Int, Int}}()
for line in eachline(joinpath(RES, "state_counts_$STATES_DATE.txt"))
    m = match(r"^(\d\.\d)\s+\d+\s+\d+\s+(\d+)\s+\d+\s+(\d+)\s+\d+$", line)
    m === nothing || (STATES[m[1]] = (parse(Int, m[2]), parse(Int, m[3])))
end

# Three significant digits, in µs, ms, or s.
function ftime(t)
    v, u = t < 1e-3 ? (t * 1e6, "\\,\\textmu s") : t < 1 ? (t * 1e3, "\\,ms") : (t, "\\,s")
    s = v < 10 ? @sprintf("%.2f", v) : v < 100 ? @sprintf("%.1f", v) : @sprintf("%.0f", v)
    return "\$$s\$$u"
end

function ferr(e)
    m, x = split(@sprintf("%.1e", e), "e")
    return "\$$(m) \\mathrm{e}\\text{-}$(-parse(Int, x))\$"
end

fspeed(x) = x < 9.95 ? @sprintf("\$%.1f\\times\$", x) : @sprintf("\$%.0f\\times\$", x)

row(law, id, M, S, tr, er, tc, ec) =
    @sprintf("%-6s & %s & %3d & %3d & %s & %s && %s & %s & %s \\\\", law, id, M, S,
             ftime(tr), ferr(er), ftime(tc), ferr(ec), fspeed(tc / tr))

lines = String[]
# moment_table.jl: "2.1    |   2 |   15 | 4.620e-04 s / 1.23e-07   | 1.089e-02 s / 2.34e-07 |   23.6x"
for line in eachline(joinpath(RES, "moment_table_$DATE.txt"))
    m = match(r"^(\d\.\d)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\S+) s / (\S+)\s*\|\s*(\S+) s / (\S+)", line)
    m === nothing && continue
    v = parse.(Float64, m.captures[4:7])
    push!(lines, row(isempty(lines) ? "normal" : "", m[1], parse(Int, m[3]),
                     STATES[m[1]][1], v...))
end
push!(lines, "\\midrule")
first_t = true
# t_moment_table.jl: "2.1   2   15    1.834e-02    1.8e-09    1.841e-02    5.9e-08        1"
for line in eachline(joinpath(RES, "t_moment_table_$DATE.txt"))
    m = match(r"^(\d\.\d)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+$", line)
    m === nothing && continue
    v = parse.(Float64, m.captures[4:7])
    # Corollary 1(b): the gradient also needs the binomial(n+2, 2) moments of
    # order ≤ 2 of the helper law, which the t_7 recursion computes along the way.
    nt = parse(Int, m[2])
    push!(lines, row(first_t ? "\$t_7\$" : "", m[1], parse(Int, m[3]) + binomial(nt + 2, 2),
                     STATES[m[1]][2], v...))
    global first_t = false
end

path = joinpath(SECTIONS, "tab_moment_bench.tex")
t = read(path, String)
head, rest = split(t, "\\midrule\n"; limit = 2)
_, tail = split(rest, "\\bottomrule"; limit = 2)
write(path, head * "\\midrule\n" * join(lines, "\n") * "\n\\bottomrule" * tail)
foreach(println, lines)
