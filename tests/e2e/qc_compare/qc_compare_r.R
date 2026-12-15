# R QC harness — runs RFlux's qcStat on the DataFrame(s) dumped by fluxit
# at after_despike_raw_data. Sources qcStat.R / inst_prob_test.R / mahrt.R
# directly from RFlux's R/ folder (RFLUX_DIR).
#
# Usage (single):
#   Rscript qc_compare_r.R --single <feather_in> <metrics_csv_out>
# Usage (batch):
#   Rscript qc_compare_r.R --batch <feather_dir> <long_metrics_csv_out>
#
# Single mode writes wide CSV with two columns: metric, value.
# Batch mode walks <feather_dir> recursively for *after_despike*.feather,
# extracts the slot label from the filename (YYYYMMDD_HHMM), runs qcStat
# on each, and writes a long CSV with columns: slot, metric, value.

suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(stringr)
  library(imputeTS)
  library(robustbase)
  library(pracma)
  library(zoo)
  library(timeDate)
  library(diptest)
  library(forecast)
})

# RFlux R source tree: the `RFLUX_DIR` env var names it; there is no default.
RFLUX_DIR <- Sys.getenv("RFLUX_DIR", "")
if (!nzchar(RFLUX_DIR) || !dir.exists(RFLUX_DIR)) {
  stop(paste0("RFlux R sources not found at '", RFLUX_DIR,
              "'. Set the RFLUX_DIR env var to the local copy of ",
              "https://github.com/icos-etc/RFlux/tree/master/R"))
}
source(file.path(RFLUX_DIR, "inst_prob_test.R"))
source(file.path(RFLUX_DIR, "mahrt.R"))

rename_to_rflux <- function(d) {
  rn <- function(d, from, to) {
    if (from %in% colnames(d) && !(to %in% colnames(d))) {
      colnames(d)[colnames(d) == from] <- to
    }
    d
  }
  d <- rn(d, "U@A", "U")
  d <- rn(d, "V@A", "V")
  d <- rn(d, "W@A", "W")
  d <- rn(d, "T_SONIC@A", "T_SONIC")
  d <- rn(d, "CO2_MIXING_RATIO@B", "CO2")
  d <- rn(d, "H2O_MIXING_RATIO@B", "H2O")
  d <- rn(d, "SA_DIAG@A", "SA_DIAG")
  # The feather dumps are written in FLUXNET display units, so sonic
  # temperature arrives in degC. RFlux's qcStat expects Kelvin (the ICOS
  # raw-file convention); only DDI is sensitive to the shift (histogram
  # of absolute values) but convert for fidelity. Guarded so K-valued
  # dumps pass through untouched.
  if ("T_SONIC" %in% colnames(d)) {
    med <- suppressWarnings(median(d$T_SONIC, na.rm = TRUE))
    if (is.finite(med) && med < 200) {
      d$T_SONIC <- d$T_SONIC + 273.15
    }
  }
  d
}

# Inline qcStat body, sans timestamp parsing. Mirrors RFlux/R/qcStat.R 1:1.
run_qcstat_inline <- function(raw_data) {
  n <- nrow(raw_data)
  HZ <- if (n > 19000) 20 else 10
  N <- max(HZ * 60 * 30, n)
  delta <- if (n < N) N - n else 0

  fmr_lgd <- function(target) {
    if (length(which(is.na(target))) == n) {
      list(fmr = 100, lgd = 1800)
    } else {
      stat <- imputeTS::statsNA(target, print_only = FALSE)
      fmr <- (stat$number_NAs + delta) / N * 100
      lgd <- max(delta, stat$longest_na_gap, na.rm = TRUE) / HZ
      list(fmr = fmr, lgd = lgd)
    }
  }

  h_pair  <- fmr_lgd(raw_data$W + raw_data$T_SONIC)
  fc_pair <- fmr_lgd(raw_data$W + raw_data$CO2)
  le_pair <- fmr_lgd(raw_data$W + raw_data$H2O)
  tau_pair <- fmr_lgd(raw_data$U + raw_data$V + raw_data$W)

  fmr_h <- h_pair$fmr; lgd_h <- h_pair$lgd
  fmr_fc <- fc_pair$fmr; lgd_fc <- fc_pair$lgd
  fmr_le <- le_pair$fmr; lgd_le <- le_pair$lgd
  fmr_tau <- tau_pair$fmr; lgd_tau <- tau_pair$lgd

  L <- 25

  IPT_v <- if (is.null(raw_data$V) || length(which(is.na(raw_data$V))) > N * 0.95) rep(NA, 11) else inst_prob_test(raw_data$V)
  IPT_u <- if (is.null(raw_data$U) || length(which(is.na(raw_data$U))) > N * 0.95) rep(NA, 11) else inst_prob_test(raw_data$U)

  if (fmr_h > 15 || lgd_h > 180) {
    D0_h <- NA; lrt_h <- NA; IPT_w <- rep(NA, 11); IPT_ts <- rep(NA, 11); M98_h <- NA; COV_wts <- NA; SADiag <- NA
  } else {
    ind_w  <- which(diff(raw_data$W)  == 0) + 1
    ind_ts <- which(diff(raw_data$T_SONIC) == 0) + 1
    D0_h <- max(length(ind_w), length(ind_ts))
    CORori <- ccf(raw_data$W, raw_data$T_SONIC, na.action = na.pass, L, plot = FALSE)$acf
    lrt_h <- if (D0_h < N * 0.9) {
      if (D0_h > 0) {
        CORsub <- ccf(replace(raw_data$W, ind_w, NA), replace(raw_data$T_SONIC, ind_ts, NA), na.action = na.pass, L, plot = FALSE)$acf
        summary(lm(CORori ~ CORsub - 1))$r.squared
      } else 1
    } else -1
    IPT_w  <- inst_prob_test(raw_data$W)
    IPT_ts <- inst_prob_test(raw_data$T_SONIC)
    M98_h  <- mahrt(data.frame(raw_data$W, raw_data$T_SONIC))$M98
    COV_wts <- cov(raw_data$W, raw_data$T_SONIC, use = "complete.obs")
    SADiag <- if (!is.null(raw_data$SA_DIAG)) length(which(raw_data$SA_DIAG == 0)) else NA
  }

  if (fmr_fc > 15 || lgd_fc > 180) {
    D0_fc <- NA; lrt_fc <- NA; IPT_co2 <- rep(NA, 11); M98_fc <- NA; COV_wco2 <- NA
  } else {
    ind_w   <- which(diff(raw_data$W)   == 0) + 1
    ind_co2 <- which(diff(raw_data$CO2) == 0) + 1
    D0_fc <- max(length(ind_w), length(ind_co2))
    CORori <- ccf(raw_data$W, raw_data$CO2, na.action = na.pass, L, plot = FALSE)$acf
    lrt_fc <- if (D0_fc < N * 0.9) {
      if (D0_fc > 0) {
        CORsub <- ccf(replace(raw_data$W, ind_w, NA), replace(raw_data$CO2, ind_co2, NA), na.action = na.pass, L, plot = FALSE)$acf
        summary(lm(CORori ~ CORsub - 1))$r.squared
      } else 1
    } else -1
    IPT_co2 <- inst_prob_test(raw_data$CO2)
    M98_fc  <- mahrt(data.frame(raw_data$W, raw_data$CO2))$M98
    COV_wco2 <- cov(raw_data$W, raw_data$CO2, use = "complete.obs")
  }

  if (fmr_le > 15 || lgd_le > 180) {
    D0_le <- NA; lrt_le <- NA; IPT_h2o <- rep(NA, 11); M98_le <- NA; COV_wh2o <- NA
  } else {
    ind_w   <- which(diff(raw_data$W)   == 0) + 1
    ind_h2o <- which(diff(raw_data$H2O) == 0) + 1
    D0_le <- max(length(ind_w), length(ind_h2o))
    CORori <- ccf(raw_data$W, raw_data$H2O, na.action = na.pass, L, plot = FALSE)$acf
    lrt_le <- if (D0_le < N * 0.9) {
      if (D0_le > 0) {
        CORsub <- ccf(replace(raw_data$W, ind_w, NA), replace(raw_data$H2O, ind_h2o, NA), na.action = na.pass, L, plot = FALSE)$acf
        summary(lm(CORori ~ CORsub - 1))$r.squared
      } else 1
    } else -1
    IPT_h2o <- inst_prob_test(raw_data$H2O)
    M98_le  <- mahrt(data.frame(raw_data$W, raw_data$H2O))$M98
    COV_wh2o <- cov(raw_data$W, raw_data$H2O, use = "complete.obs")
  }

  if (fmr_tau > 15 || lgd_tau > 180) {
    D0_tau <- NA; lrt_tau <- NA; M98_tau <- NA
  } else {
    ind_w <- which(diff(raw_data$W) == 0) + 1
    ind_u <- which(diff(raw_data$U) == 0) + 1
    ind_v <- which(diff(raw_data$V) == 0) + 1
    D0_tau <- max(length(ind_w), length(ind_u), length(ind_v))
    CORori_wu <- ccf(raw_data$W, raw_data$U, na.action = na.pass, L, plot = FALSE)$acf
    CORori_wv <- ccf(raw_data$W, raw_data$V, na.action = na.pass, L, plot = FALSE)$acf
    lrt_tau <- if (D0_tau < N * 0.9) {
      if (D0_tau > 0) {
        CORsub_wu <- ccf(replace(raw_data$W, ind_w, NA), replace(raw_data$U, ind_u, NA), na.action = na.pass, L, plot = FALSE)$acf
        CORsub_wv <- ccf(replace(raw_data$W, ind_w, NA), replace(raw_data$V, ind_v, NA), na.action = na.pass, L, plot = FALSE)$acf
        max(summary(lm(CORori_wu ~ CORsub_wu - 1))$r.squared,
            summary(lm(CORori_wv ~ CORsub_wv - 1))$r.squared)
      } else 1
    } else -1
    M98_wu <- mahrt(data.frame(raw_data$W, raw_data$U))
    M98_wv <- mahrt(data.frame(raw_data$W, raw_data$V))
    M98_tau <- max(M98_wu$M98, M98_wv$M98)
  }

  ipt_names <- c("Skew", "Kurt", "KID0", "KID", "HF5", "HF10", "HD5", "HD10", "AL1", "DDI", "DIP")
  results <- unlist(c(SADiag, fmr_h, lgd_h, fmr_fc, lgd_fc, fmr_le, lgd_le, fmr_tau, lgd_tau,
                      IPT_u, IPT_v, IPT_w, D0_tau, lrt_tau, M98_tau,
                      IPT_ts, COV_wts, D0_h, lrt_h, M98_h,
                      IPT_co2, COV_wco2, D0_fc, lrt_fc, M98_fc,
                      IPT_h2o, COV_wh2o, D0_le, lrt_le, M98_le),
                    use.names = FALSE)
  names(results) <- c("SADiag", "FMR_H", "LGD_H", "FMR_Fc", "LGD_Fc", "FMR_LE", "LGD_LE", "FMR_TAU", "LGD_TAU",
                      paste0(ipt_names, "_u"),
                      paste0(ipt_names, "_v"),
                      paste0(ipt_names, "_w"), "N0_TAU", "LSR_TAU", "M98_TAU",
                      paste0(ipt_names, "_ts"), "COV_wts", "N0_H", "LSR_H", "M98_H",
                      paste0(ipt_names, "_co2"), "COV_wco2", "N0_Fc", "LSR_Fc", "M98_Fc",
                      paste0(ipt_names, "_h2o"), "COV_wh2o", "N0_LE", "LSR_LE", "M98_LE")
  results
}

run_one_feather <- function(feather_path) {
  df <- as.data.frame(arrow::read_feather(feather_path))
  df <- rename_to_rflux(df)
  required <- c("U", "V", "W", "T_SONIC", "CO2", "H2O")
  if (length(setdiff(required, colnames(df))) > 0) {
    stop("Required columns missing after rename: ",
         paste(setdiff(required, colnames(df)), collapse = ", "))
  }
  run_qcstat_inline(df)
}

extract_slot_label <- function(feather_path) {
  m <- regmatches(feather_path,
                  regexpr("[0-9]{8}_[0-9]{4}", feather_path))
  if (length(m) == 0) NA_character_ else m
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3 || !(args[[1]] %in% c("--single", "--batch"))) {
  stop("Usage:\n  Rscript qc_compare_r.R --single <feather_in> <metrics_csv_out>\n  Rscript qc_compare_r.R --batch <feather_dir> <long_metrics_csv_out>")
}
mode <- args[[1]]
in_path <- args[[2]]
out_csv <- args[[3]]

if (mode == "--single") {
  cat("Running qcStat on", in_path, "\n")
  results <- run_one_feather(in_path)
  out_df <- data.frame(metric = names(results), value = as.numeric(results),
                       stringsAsFactors = FALSE)
  write.csv(out_df, out_csv, row.names = FALSE, quote = FALSE)
  cat("Wrote", out_csv, "\n")
} else {
  feathers <- list.files(in_path, pattern = "after_despike.*\\.feather$",
                         full.names = TRUE, recursive = TRUE)
  cat("Found", length(feathers), "feather files under", in_path, "\n")
  rows <- vector("list", length(feathers))
  t0 <- Sys.time()
  for (i in seq_along(feathers)) {
    fp <- feathers[i]
    slot <- extract_slot_label(fp)
    res <- tryCatch(run_one_feather(fp),
                    error = function(e) {
                      message(sprintf("  [%d/%d] %s -- ERROR: %s",
                                      i, length(feathers), slot, conditionMessage(e)))
                      NULL
                    })
    if (!is.null(res)) {
      rows[[i]] <- data.frame(slot = slot,
                              metric = names(res),
                              value = as.numeric(res),
                              stringsAsFactors = FALSE)
    }
    if (i %% 25 == 0 || i == length(feathers)) {
      dt <- as.numeric(Sys.time() - t0, units = "secs")
      cat(sprintf("  [%d/%d] %s  (elapsed %.1fs)\n",
                  i, length(feathers), slot, dt))
    }
  }
  long <- do.call(rbind, rows)
  cat("Writing long CSV (", nrow(long), "rows) to", out_csv, "\n")
  write.csv(long, out_csv, row.names = FALSE, quote = FALSE)
  cat("Done in", sprintf("%.1f", as.numeric(Sys.time() - t0, units = "secs")), "s\n")
}
