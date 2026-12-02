#!/bin/sh
# Second stage of the 2026-12-02 reruns: a clean fit_table_closed.jl (the
# first run overlapped another Julia process) and the two moment tables on
# the standardised problem. Sequential, single-threaded.
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
R=experiments/results; D=2026-12-02
for s in fit_table_closed moment_table t_moment_table; do
  t=$(date +%s); echo "== $s ($(date))"
  julia --project=experiments experiments/$s.jl > $R/${s}_$D.txt 2>&1
  echo "   exit $? after $(( $(date +%s) - t )) s"
done
echo "== all done ($(date))"
