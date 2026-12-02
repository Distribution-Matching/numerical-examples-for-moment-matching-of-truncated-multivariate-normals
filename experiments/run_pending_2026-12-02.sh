#!/bin/sh
# Sequential, single-threaded rerun of the benchmarks pending on 2026-12-02.
# The two moment tables were rerun on the standardised problem, and
# fit_table_closed.jl rerun cleanly, by run_final_2026-12-03.sh.
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
R=experiments/results; D=2026-12-02
run() { out=$1; shift; s=$(date +%s); echo "== $* -> $out ($(date))"
        "$@" > "$R/$out" 2>&1; echo "   exit $? after $(( $(date +%s) - s )) s"; }
J="julia --project=experiments"
run moment_table_$D.txt          $J experiments/moment_table.jl
run t_moment_table_$D.txt        $J experiments/t_moment_table.jl
run t_gradient_table_$D.txt      $J experiments/t_gradient_table.jl 7.1 8.1 10.1
run t_limit_$D.txt               $J experiments/t_limit.jl
run fit_table_closed_$D.txt      $J experiments/fit_table_closed.jl
run fit_bench_A_$D.txt           $J experiments/fit_table.jl A
run tmvtnorm_adapter_$D.txt      $J experiments/tmvtnorm_adapter.jl
run t_fit_table_$D.txt           $J experiments/t_fit_table.jl
echo "== all done ($(date))"
