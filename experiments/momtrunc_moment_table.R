# momtrunc_moment_table.R
#
# R half of momtrunc_moment_table.jl. Times the R package MomTrunc
# (Galarza et al.), which implements the Kan-Robotti recursion for the
# truncated normal and its extension to the truncated Student-t, on the
# moment tables of the paper's moment-cost table.
#
# Usage: Rscript experiments/momtrunc_moment_table.R <dir>
#
# For each <dir>/cfg_<name>_<law>.txt written by the Julia driver, reads
#   line 1: law ("normal" or "t"), line 2: nu (ignored for the normal),
#   line 3: mu, line 4: Sigma (row-major), line 5: lower, line 6: upper
# (fields separated by ";") and <dir>/kappa_<name>_<law>.txt (one
# exponent vector per line, ";"-separated). It computes E[X^kappa | X in A]
# for every listed kappa with |kappa| >= 1 by three strategies:
#   percall : one momentsTMD(kappa) call per kappa (each call computes the
#             grid of all moments componentwise <= kappa; we keep the top);
#   maximal : one call per listed kappa that is maximal in the list
#             (componentwise), reading every kappa off the returned grids;
#   grid    : a single momentsTMD(rep(max order, n)) call, a superset.
# A strategy that errors or returns a non-finite value is reported as NA.
# Writes <dir>/momtrunc_<name>_<law>.txt with the minimum wall-clock of
# each strategy (seconds) and the moments of the fastest valid strategy.

suppressPackageStartupMessages({
  library(MomTrunc)
  library(microbenchmark)
})

args <- commandArgs(trailingOnly = TRUE)
dir <- if (length(args) >= 1) args[1] else "experiments/results/momtrunc"

parse_num <- function(s) {
  v <- strsplit(trimws(s), ";", fixed = TRUE)[[1]]
  as.numeric(ifelse(v == "Inf", "Inf", ifelse(v == "-Inf", "-Inf", v)))
}

key <- function(k) paste(k, collapse = ",")

call_tmd <- function(kappa, cfg) {
  if (cfg$law == "normal") {
    momentsTMD(kappa, lower = cfg$lower, upper = cfg$upper,
               mu = cfg$mu, Sigma = cfg$Sigma, dist = "normal")
  } else {
    momentsTMD(kappa, lower = cfg$lower, upper = cfg$upper,
               mu = cfg$mu, Sigma = cfg$Sigma, nu = cfg$nu, dist = "t")
  }
}

# Look up E[X^kappa] in a momentsTMD grid (columns k1..kn, then E[k]).
lookup <- function(grid, kappa) {
  n <- length(kappa)
  K <- as.matrix(grid[, 1:n, drop = FALSE])
  hit <- which(apply(K, 1, function(r) all(r == kappa)))
  if (length(hit) != 1) return(NA_real_)
  grid[hit, n + 1]
}

strategy <- function(name, cfg, kappas) {
  n <- length(cfg$mu)
  run <- switch(name,
    percall = function() {
      vapply(kappas, function(k) lookup(call_tmd(k, cfg), k), 0.0)
    },
    maximal = function() {
      dominated <- function(i) any(vapply(seq_along(kappas), function(j)
        j != i && all(kappas[[j]] >= kappas[[i]]) && any(kappas[[j]] > kappas[[i]]),
        TRUE))
      tops <- kappas[!vapply(seq_along(kappas), dominated, TRUE)]
      grids <- lapply(tops, function(k) call_tmd(k, cfg))
      vapply(kappas, function(k) {
        for (g in grids) { v <- lookup(g, k); if (!is.na(v)) return(v) }
        NA_real_
      }, 0.0)
    },
    grid = function() {
      top <- rep(max(vapply(kappas, sum, 0)), n)
      g <- call_tmd(top, cfg)
      vapply(kappas, function(k) lookup(g, k), 0.0)
    })
  set.seed(20261113)
  first <- tryCatch(run(), error = function(e) { message("  ", name, ": ", conditionMessage(e)); NULL })
  if (is.null(first) || any(!is.finite(first))) return(list(time = NA_real_, values = NULL))
  # Minimum wall-clock, as BenchmarkTools.@belapsed on the Julia side.
  # Repetitions adapt to the cost of one run (at most ~60 s in total).
  t1 <- system.time(run())[["elapsed"]]
  reps <- max(2L, min(20L, as.integer(60 / max(t1, 1e-3))))
  mb <- microbenchmark(run(), times = reps, unit = "s")
  list(time = min(mb$time) / 1e9, values = first)
}

files <- sort(list.files(dir, pattern = "^cfg_.*\\.txt$", full.names = TRUE))
for (f in files) {
  tag <- sub("^cfg_(.*)\\.txt$", "\\1", basename(f))
  L <- readLines(f)
  mu <- parse_num(L[3]); n <- length(mu)
  cfg <- list(law = trimws(L[1]), nu = as.numeric(L[2]), mu = mu,
              Sigma = matrix(parse_num(L[4]), n, n, byrow = TRUE),
              lower = parse_num(L[5]), upper = parse_num(L[6]))
  kappas <- lapply(readLines(file.path(dir, paste0("kappa_", tag, ".txt"))),
                   function(s) as.integer(parse_num(s)))
  kappas <- kappas[vapply(kappas, sum, 0) >= 1]
  message("config ", tag, ": ", length(kappas), " moments")
  res <- list()
  for (s in c("percall", "maximal", "grid")) {
    res[[s]] <- strategy(s, cfg, kappas)
    message(sprintf("  %-8s %s", s,
                    if (is.na(res[[s]]$time)) "failed" else sprintf("%.4g s", res[[s]]$time)))
  }
  times <- vapply(res, function(r) r$time, 0.0)
  best <- names(which.min(times))
  out <- c(sprintf("time;%s", paste(sprintf("%s=%s", names(times),
                                             ifelse(is.na(times), "NA", sprintf("%.6e", times))),
                                     collapse = ";")),
           sprintf("best;%s", best),
           vapply(seq_along(kappas), function(i)
             sprintf("%s;%.16e", key(kappas[[i]]), res[[best]]$values[i]), ""))
  writeLines(out, file.path(dir, paste0("momtrunc_", tag, ".txt")))
}
