# =============================================================================
#  Caffeine changes what effort is worth - Experiment 2
#  Complete analysis script: raw data -> analysis dataset -> models -> figures
# =============================================================================
#
#  This script reproduces every Experiment 2 result reported in the manuscript
#  from the raw Inquisit output.
#
#  STEP 1  Read the raw Inquisit n-back / COG-ED files (.iqdat) and compute,
#          per session: training d' (2- to 6-back), the four indifference
#          points, the average indifference point (AIP), total points won and
#          the forced 5-back d'.
#  STEP 2  Add the experimental conditions and trait covariates (drink,
#          instruction, Need for Cognition, age, sex, habitual caffeine), the
#          drink-survey caffeine rating, the NASA-TLX ratings, the Stroop task
#          and the cardiac recordings (Movisens).
#  STEP 3  Define the analysis samples.
#  STEP 4  Statistical models
#          4.1 Manipulation check (drink-survey rating)
#          4.2 Model selection by AICc (Tables S1-S3)
#          4.3 Main models (Tables 2-4)
#          4.4 Bayes factors (Table 5)
#          4.5 Need for Cognition as moderator
#          4.6 Sensitivity analyses (participant coding / exclusions)
#          4.7 Johnson-Neyman: caffeine effect across rated effort (Figure 5)
#          4.8 Told versus believed: within-person analysis (Figure S-told)
#          4.9 Stroop: model selection and models (supplementary)
#          4.10 Stroop interference and forced 5-back d'
#          4.11 Heart rate and HRV (exploratory; subset of participants)
#          4.12 Training-phase d' per n-back level, by session (supplementary)
#          4.13 Points won adjusted for the AIP (supplementary)
#  STEP 5  Figures
#          Figure 2-4 (combined): violin plots by session
#          Figure 5: NASA-TLX and Johnson-Neyman
#          Supplementary figure: told versus believed
#          Supplementary figure: Stroop interference vs forced 5-back d'
#          Manuscript violin figures (AIP, win amount, d'), style of the original
#          Python figures, n = 80
#
# -----------------------------------------------------------------------------
#  INPUT FILES (all in the working directory)
#    raw/                            unzipped raw Inquisit files
#                                    (nbackntlx_2023_egvntnu_raw_<ID>_<date>.iqdat)
#    merged_data.rds                 conditions per session (drug = drink
#                                    received, belief = drink participants were
#                                    told they received) and trait covariates
#                                    (NFC_sum, age, sex, caf)
#    drink_belief_by_condition.csv   drink survey: caffeine rating (1-10) per
#                                    session, with the drink and instruction
#                                    recorded at the time of testing
#    ntlx7.rds                       NASA-TLX (7-item, raw subscales 1-21)
#    stroop_data.rds                 Stroop summary values per session (Inquisit
#                                    expressions: mean correct RT and proportion
#                                    correct for congruent / incongruent trials)
#    hrvdata_session1and2.csv        Movisens export, one row per minute: heart
#                                    rate (Hr [1/min]) and RMSSD (HrvRmssd [ms]);
#                                    semicolon-separated, decimal comma
#
#  MATCHING: every data source is matched to the COG-ED sessions on participant
#  ID AND test date, never on the session label. Session labels differ between
#  files for some participants (e.g. 5351 in merged_data.rds and 6942 in the HRV
#  export are labelled in reverse date order).
#
#  OUTPUT
#    output/   analysis dataset and all result tables (.csv)
#    figures/  all figures (.png)
#
#  PACKAGES  lme4, lmerTest, ggplot2, patchwork, systemfonts  (ragg optional, for PNGs)
#            Tested with lme4 2.0-6, lmerTest 3.2-1, ggplot2 4.0.3, patchwork 1.3.2
#            (versions are printed at the end of the run)
#
# -----------------------------------------------------------------------------
#  CODING AND DESIGN DECISIONS (see Methods)
#  * Drug (drink received) and belief (what participants were told) are dummy
#    coded: decaf = 0, caffeine = 1. With this coding the "Drug" coefficient is
#    the caffeine effect among participants TOLD DECAF; the effect among those
#    told caffeine is obtained by releveling belief (reported as a simple effect).
#  * Session: the earlier test date is session 1 (coded 0), the later session 2
#    (coded 1).
#  * Participant 3411: the raw file of the second session was saved under the
#    ID 4311 (typing error at test). It is re-labelled 3411.
#  * Participant 5351: the drink and instruction are taken from the drink survey
#    completed at each session (merged_data.rds has them the other way round).
#    Set CODE_5351 <- "merged_data" to use merged_data.rds instead.
#  * Participants 4134 and 4239 received the same drink in both sessions; they
#    are retained (as in the manuscript).
#  * Participant 4092 has no Need for Cognition (NFC) score. Models that include
#    NFC therefore use 80 participants; models without NFC use 81.
#  * Forced 5-back d' < 0 (below chance; 3943 session 2 and 3987 session 1) are
#    excluded from the d' analyses only.
#  * d' follows Inquisit's own convention: a hit or false-alarm rate of exactly
#    1 or 0 is given a z-score of +6 or -6.
#  * AIP is reported on the scale used in the manuscript, i.e. the sum of the
#    four indifference points (3- to 6-back vs 1-back) divided by 5, as in the
#    original Inquisit/merged_data variable `aveIP`. AIP_mean4 (sum / 4) is also
#    written to the dataset; all test statistics are identical on either scale.
#  * Mixed models: random intercept per participant, maximum likelihood
#    (REML = FALSE), Satterthwaite degrees of freedom (lmerTest).
#  * Bayes factors: BIC approximation (Wagenmakers, 2007),
#    BF01 = exp((BIC_alternative - BIC_null) / 2), with the number of sessions
#    in the BIC penalty; the version with the number of participants is also
#    reported.
# =============================================================================

suppressPackageStartupMessages({
  library(lme4)        # mixed models
  library(lmerTest)    # Satterthwaite df and p-values for lmer
  library(ggplot2)     # figures
  library(patchwork)   # figure assembly
})

# ---- working directory -------------------------------------------------------
# All paths are relative to the folder that contains this script. When the script
# is run with source() or Rscript, or from RStudio, the working directory is set to
# that folder automatically; otherwise set it yourself with setwd().
script_dir <- tryCatch({
  of <- NULL                                                                         # source()
  for (fr in rev(sys.frames())) if (!is.null(fr$ofile)) { of <- fr$ofile; break }
  if (!is.null(of)) dirname(normalizePath(of)) else stop()
}, error = function(e) {
  arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)                         # Rscript
  if (length(arg)) return(dirname(normalizePath(sub("^--file=", "", arg[1]))))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { # RStudio
    p <- rstudioapi::getSourceEditorContext()$path
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  NULL
})
if (!is.null(script_dir)) setwd(script_dir)
cat("Working directory:", getwd(), "\n")

# ---- settings ----------------------------------------------------------------
RAW_DIR      <- "raw"
OUT_DIR      <- "output"
FIG_DIR      <- "figures"
CODE_5351    <- "survey"            # "survey" (manuscript) or "merged_data"
ID_FIX       <- c("4311" = "3411")  # raw-file ID -> true participant ID
LIGHT_BROWN  <- "#D9B98C"           # decaf
DARK_BROWN   <- "#6B4226"           # caffeine
dir.create(OUT_DIR, showWarnings = FALSE)
dir.create(FIG_DIR, showWarnings = FALSE)
PNG <- if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else "png"

# Small helpers used throughout
fmt_p <- function(p) ifelse(p < .001, "< .001", sub("^0", "", sprintf("%.3f", p)))
r3    <- function(df) { df[] <- lapply(df, function(v) if (is.numeric(v)) round(v, 3) else v); df }
say   <- function(...) cat("\n", strrep("=", 78), "\n", ..., "\n", strrep("=", 78), "\n", sep = "")


# =============================================================================
# STEP 1. RAW INQUISIT FILES -> ONE ROW PER SESSION
# =============================================================================
# Structure of each raw file (identical for all participants):
#   block1                  practice, levels 1-6
#   block2 ... block6       training: one block at 2-back, three blocks at each
#                           of 3- to 6-back (used for training d')
#   block5_13 ... block5_16 choice phase: 1-back versus 3-, 4-, 5- or 6-back,
#                           six titrated choices each (indifference points)
#   block5 after the choice phase
#                           three forced 5-back rounds (forced 5-back d')
# Each trial row holds the signal-detection outcome in values.trial_Hit,
# values.trial_Miss, values.trial_FA and values.trial_CR.
say("STEP 1  Reading raw Inquisit files")

# d' as computed by Inquisit: rates of exactly 0 or 1 are set to z = -6 / +6
dprime_inquisit <- function(H, M, FA, CR) {
  if (H + M == 0 || FA + CR == 0) return(NA_real_)
  z <- function(p) if (p == 1) 6 else if (p == 0) -6 else qnorm(p)
  z(H / (H + M)) - z(FA / (FA + CR))
}
sdt_counts <- function(x) c(H = sum(x$values.trial_Hit), M  = sum(x$values.trial_Miss),
                            FA = sum(x$values.trial_FA), CR = sum(x$values.trial_CR))

parse_session <- function(f) {
  d <- read.delim(f, check.names = FALSE, stringsAsFactors = FALSE,
                  na.strings = c("nan", "NaN", "NA", ""))
  is_choice    <- grepl("^block5_1[3-6]$", d$blockcode)
  first_choice <- min(d$blocknum[grepl("Selection$", d$blockcode)])  # start of choice phase
  last_choice  <- max(d$blocknum[is_choice])                         # end of choice phase
  out <- data.frame(file = basename(f), ID_in_file = as.character(d$subject[1]),
                    date = sprintf("%06d", as.integer(d$date[1])), time = d$time[1])
  # training d' at 2- to 6-back: blocks before the choice phase
  for (N in 2:6) {
    tb <- d[d$blockcode == paste0("block", N) & d$blocknum < first_choice, ]
    out[[paste0("train_dprime_N", N)]] <- do.call(dprime_inquisit, as.list(sdt_counts(tb)))
  }
  # forced 5-back: the block5 rounds after the choice phase
  fb <- d[d$blockcode == "block5" & d$blocknum > last_choice, ]
  fc <- sdt_counts(fb)
  out$forced_dprime  <- do.call(dprime_inquisit, as.list(fc))
  out$forced_hits    <- fc[["H"]];  out$forced_misses <- fc[["M"]]
  out$forced_FA      <- fc[["FA"]]; out$forced_CR     <- fc[["CR"]]
  # indifference point for each comparison (1-back vs 3/4/5/6-back): the reward
  # offered for 1-back after the last titration step, moved half a step in the
  # direction of the final choice
  for (lev in 3:6) {
    s <- d[d$blockcode == paste0("block5_1", lev, "Selection") & d$trialcode == "NlevelSelection", ]
    s <- s[order(s$blocknum), ]; k <- nrow(s)
    out[[paste0("IP", lev)]] <- if (k == 0) NA_real_ else
      s$values.level1Reward[k] + ifelse(s$values.N[k] > 1, 1, -1) * s$values.adjust[k] / 2
  }
  out$winAmountTotal <- tail(d$values.winAmountTotal, 1)              # total points won
  out
}

# Files are searched in RAW_DIR and its subfolders (e.g. raw/nbackntlx_2023_egvntnu_raw/),
# case-insensitively, and also accepted with a trailing .txt (Windows may add it).
raw_files <- list.files(RAW_DIR, pattern = "_raw_.*\\.iqdat(\\.txt)?$", full.names = TRUE,
                        recursive = TRUE, ignore.case = TRUE)
if (length(raw_files) == 0)
  stop("No raw .iqdat files found in '", normalizePath(RAW_DIR, mustWork = FALSE),
       "'. Working directory is '", getwd(), "'. Set the working directory to the folder ",
       "that contains this script and the 'raw' folder (RStudio: Session > Set Working ",
       "Directory > To Source File Location), or change RAW_DIR.")
sess <- do.call(rbind, lapply(raw_files, parse_session))
sess$ID <- ifelse(sess$ID_in_file %in% names(ID_FIX), ID_FIX[sess$ID_in_file], sess$ID_in_file)
sess$train_dprime_mean <- rowMeans(sess[, paste0("train_dprime_N", 2:6)])
sess$AIP       <- (sess$IP3 + sess$IP4 + sess$IP5 + sess$IP6) / 5   # manuscript scale (= aveIP)
sess$AIP_mean4 <- (sess$IP3 + sess$IP4 + sess$IP5 + sess$IP6) / 4   # plain mean of the four IPs
cat(sprintf("Read %d raw files from %d participants.\n", nrow(sess), length(unique(sess$ID))))
cat("Re-labelled:", paste(sess$ID_in_file[sess$ID != sess$ID_in_file], "->",
                          sess$ID[sess$ID != sess$ID_in_file]), "\n")


# =============================================================================
# STEP 2. CONDITIONS, COVARIATES, DRINK SURVEY, NASA-TLX
# =============================================================================
say("STEP 2  Adding conditions, covariates, drink survey and NASA-TLX")

# ---- 2a. Conditions and trait covariates (merged_data.rds), matched on test date
md <- readRDS("merged_data.rds")
md$ID   <- as.character(md$ID)
md$date <- sprintf("%06d", as.integer(md$script.startdate))
cond <- md[, c("ID", "date", "drug", "belief", "NFC_sum", "age", "sex", "caf")]
cond$drug <- as.character(cond$drug); cond$belief <- as.character(cond$belief)
dat <- merge(sess, cond, by = c("ID", "date"), all.x = TRUE)
dat <- subset(dat, !is.na(drug))   # sessions of participants in the study sample
cat(sprintf("Sessions with condition data: %d from %d participants.\n",
            nrow(dat), length(unique(dat$ID))))

# Check: the rebuilt variables equal the summary values stored by Inquisit
chk <- merge(dat, md, by = c("ID", "date"), suffixes = c("", ".md"))
cat(sprintf("Check against Inquisit summary values (max abs difference):\n  AIP %.1e | points won %.1e | forced 5-back d' %.1e\n",
            max(abs(chk$AIP - chk$aveIP)), max(abs(chk$winAmountTotal - chk$values.winAmountTotal)),
            max(abs(chk$forced_dprime - chk$values.dprime_N5))))

# ---- 2b. Drink survey: caffeine rating (1 = surely decaf ... 10 = surely caffeine)
srv <- read.csv("drink_belief_by_condition.csv", colClasses = c(ID = "character"))
srv$date <- format(as.Date(sub("^drink_survey_\\d+_(\\d\\d-\\d\\d-\\d\\d)-.*", "\\1", srv$file),
                           "%y-%m-%d"), "%m%d%y")             # test date from the file name
key <- function(id, date) paste(id, date)
dat$rating <- srv$rating[match(key(dat$ID, dat$date), key(srv$ID, srv$date))]

# Participant 5351: drink and instruction as recorded in the drink survey
if (CODE_5351 == "survey") {
  i <- which(dat$ID == "5351")
  j <- match(key(dat$ID[i], dat$date[i]), key(srv$ID, srv$date))
  dat$drug[i] <- srv$drug[j]; dat$belief[i] <- srv$told[j]
}
cat("5351 coded from:", CODE_5351, "\n")

# ---- 2c. NASA-TLX (effort and frustration subscales), matched on test date
tlx <- readRDS("ntlx7.rds")
tlx <- data.frame(ID = as.character(tlx$ID), date = sprintf("%06d", as.integer(tlx$date)),
                  tlx_effort = tlx$nasatlx7_effort_response,
                  tlx_frustration = tlx$nasatlx7_frustration_response,
                  tlx_mentaldemand = tlx$nasatlx7_mentaldemand_response)
dat <- merge(dat, tlx, by = c("ID", "date"), all.x = TRUE)

# ---- 2d. Stroop task (stroop_data.rds), matched on test date
# Interference as defined in the Methods:
#   RT interference       = (incongruent RT - congruent RT) / congruent RT
#                           (mean RT of correct trials; proportional slowing)
#   accuracy interference = proportion correct congruent - proportion correct incongruent
# Larger values = more interference (poorer inhibitory control).
# Note: the column `stroop_RT` in stroop_data.rds is the raw difference in ms; it
# is kept as stroop_RT_ms. 3411 has no Stroop data.
st <- readRDS("stroop_data.rds")
st <- data.frame(ID = as.character(st$ID), date = sprintf("%06d", as.integer(st$script.startdate)),
                 stroop_RT_rel = (st$expressions.meanRTcorr_incongruent - st$expressions.meanRTcorr_congruent) /
                                  st$expressions.meanRTcorr_congruent,
                 stroop_RT_ms  = st$expressions.meanRTcorr_incongruent - st$expressions.meanRTcorr_congruent,
                 stroop_acc    = st$expressions.propcorrect_congruent - st$expressions.propcorrect_incongruent)
dat <- merge(dat, st, by = c("ID", "date"), all.x = TRUE)
cat(sprintf("Stroop: %d sessions matched; no Stroop data for: %s\n", sum(!is.na(dat$stroop_RT_rel)),
            paste(unique(dat$ID[is.na(dat$stroop_RT_rel)]), collapse = ", ")))

# ---- 2e. Heart rate and HRV (Movisens), matched on recording date
# Quality control (as preregistered for the physiological measures / Supplement):
#   minute level : HR outside 40-180 bpm and RMSSD <= 0 or > 300 ms set to missing
#   duplicates   : participants whose HR series is identical in both sessions (the
#                  same recording copied to both) are excluded
#   session level: >= 30 valid minutes required; session-mean HR outside 45-120 bpm
#                  treated as artefact; RMSSD summarised by its median (skewed) and
#                  log-transformed
hrv <- read.csv2("hrvdata_session1and2.csv", check.names = FALSE, stringsAsFactors = FALSE)
names(hrv) <- trimws(gsub('"', "", names(hrv)))
hrv <- data.frame(ID = as.character(hrv$ID), hrv_label = hrv$session,
                  date = format(as.Date(substr(hrv[["Date abs [yyyy-mm-dd]"]], 1, 10)), "%m%d%y"),
                  HR = suppressWarnings(as.numeric(hrv[["Hr [1/min]"]])),
                  RMSSD = suppressWarnings(as.numeric(hrv[["HrvRmssd [ms]"]])))
hrv$HR[hrv$HR < 40 | hrv$HR > 180] <- NA
hrv$RMSSD[hrv$RMSSD <= 0 | hrv$RMSSD > 300] <- NA
sig <- tapply(hrv$HR, list(hrv$ID, hrv$hrv_label),
              function(x) paste(round(x[!is.na(x)], 6), collapse = ","))
hrv_dupes <- rownames(sig)[!is.na(sig[, 1]) & !is.na(sig[, 2]) & nchar(sig[, 1]) > 0 & sig[, 1] == sig[, 2]]
cat("HRV: identical recordings in both sessions (excluded):", paste(hrv_dupes, collapse = ", "), "\n")
hrv <- subset(hrv, !ID %in% hrv_dupes)
hs <- do.call(rbind, lapply(split(hrv, list(hrv$ID, hrv$date), drop = TRUE), function(g)
  data.frame(ID = g$ID[1], date = g$date[1], hrv_n_HR = sum(!is.na(g$HR)), hrv_n_RMSSD = sum(!is.na(g$RMSSD)),
             HR = mean(g$HR, na.rm = TRUE), RMSSD = median(g$RMSSD, na.rm = TRUE))))
hs <- subset(hs, hrv_n_HR >= 30)
hs$RMSSD[hs$hrv_n_RMSSD < 30] <- NA
hs$HR[hs$HR < 45 | hs$HR > 120] <- NA
hs$logRMSSD <- log(hs$RMSSD)
dat <- merge(dat, hs[, c("ID", "date", "HR", "logRMSSD", "hrv_n_HR")], by = c("ID", "date"), all.x = TRUE)
cat(sprintf("HRV: %d sessions (HR) and %d sessions (log RMSSD) matched to the analysis sample\n",
            sum(!is.na(dat$HR)), sum(!is.na(dat$logRMSSD))))

# ---- 2f. Session order by test date, factors and derived variables
dat$test_date <- as.Date(dat$date, "%m%d%y")
dat <- dat[order(dat$ID, dat$test_date), ]
dat$session <- ave(as.numeric(dat$test_date), dat$ID, FUN = function(x) rank(x, ties.method = "first"))
dat$session <- factor(paste0("session", dat$session), levels = c("session1", "session2"))
dat$drug    <- factor(dat$drug,   levels = c("decaf", "caffeine"))
dat$belief  <- factor(dat$belief, levels = c("decaf", "caffeine"))
dat$ID      <- factor(dat$ID)
dat$dprime5 <- ifelse(dat$forced_dprime < 0, NA, dat$forced_dprime)  # below-chance sessions out
# honesty group: told the drink they received; deception group: told the opposite
dat$group <- ave(as.integer(dat$drug != dat$belief), dat$ID, FUN = max)
dat$group <- factor(ifelse(dat$group == 1, "deception", "honesty"), levels = c("honesty", "deception"))

write.csv(dat, file.path(OUT_DIR, "exp2_analysis_dataset.csv"), row.names = FALSE)
cat(sprintf("Analysis dataset: %d sessions, %d participants -> %s\n", nrow(dat),
            nlevels(dat$ID), file.path(OUT_DIR, "exp2_analysis_dataset.csv")))
cat("Forced 5-back d' < 0 (excluded from d' models):",
    paste(dat$ID[which(dat$forced_dprime < 0)], dat$session[which(dat$forced_dprime < 0)]), "\n")


# =============================================================================
# STEP 3. ANALYSIS SAMPLES
# =============================================================================
say("STEP 3  Analysis samples")
outcomes <- c(AIP = "AIP", win = "winAmountTotal", dprime = "dprime5")
out_label <- c(AIP = "Average indifference point", win = "Total points won",
               dprime = "Forced 5-back d'")
cat(sprintf("All participants: %d (sessions: %d)\n", nlevels(dat$ID), nrow(dat)))
cat(sprintf("With NFC (models with NFC): %d participants\n", length(unique(dat$ID[!is.na(dat$NFC_sum)]))))
cat("No NFC score:", as.character(unique(dat$ID[is.na(dat$NFC_sum)])), "\n")


# =============================================================================
# STEP 4. STATISTICAL MODELS
# =============================================================================

# Coefficient table of an lmer model in a fixed order
coef_names <- c(Intercept = "(Intercept)", Drug = "drugcaffeine", Belief = "beliefcaffeine",
                Session = "sessionsession2", NFC = "NFC_sum",
                `Drug x belief` = "drugcaffeine:beliefcaffeine")
coef_table <- function(m) {
  co <- summary(m)$coefficients
  k  <- coef_names[coef_names %in% rownames(co)]
  data.frame(term = names(k), b = co[k, 1], SE = co[k, 2], df = co[k, 3], t = co[k, 4],
             p = co[k, 5], row.names = NULL)
}
n_part <- function(m) nlevels(droplevels(model.frame(m)$ID))
bic_n  <- function(m, n) -2 * as.numeric(logLik(m)) + attr(logLik(m), "df") * log(n)

# ---- 4.1 Manipulation check ---------------------------------------------------
say("4.1  Manipulation check: drink-survey caffeine rating ~ drug * belief")
# (the participant variance is estimated at zero here - a "singular fit" message is
#  expected and does not affect the fixed effects)
mani <- lmer(rating ~ drug * belief + (1 | ID), dat, REML = FALSE)
mani_tab <- coef_table(mani)
print(r3(mani_tab), row.names = FALSE)
cat(sprintf("n = %d participants, %d sessions\n", n_part(mani), nobs(mani)))
cat("Mean rating by instruction (rows) and drink (columns):\n")
print(round(tapply(dat$rating, list(told = dat$belief, drink = dat$drug), mean, na.rm = TRUE), 2))
write.csv(mani_tab, file.path(OUT_DIR, "manipulation_check.csv"), row.names = FALSE)

# ---- 4.2 Model selection (Tables S1-S3) ---------------------------------------
# Five nested candidate models, compared by AICc on the same complete cases.
say("4.2  Model selection by AICc (Tables S1-S3)")
candidates <- c("drug * belief",
                "drug * belief + session",
                "drug * belief + session + NFC_sum",
                "drug * belief + session + NFC_sum + caf",
                "drug * belief + session + NFC_sum + caf + sex + age")
cand_label <- c("Drug, belief, drug x belief", "+ session", "+ NFC",
                "+ habitual caffeine", "+ age, sex")
aicc_table <- function(y) {
  cc <- dat[complete.cases(dat[, c(y, "NFC_sum", "caf", "sex", "age")]), ]
  fits <- lapply(candidates, function(r) lmer(as.formula(paste(y, "~", r, "+ (1|ID)")), cc, REML = FALSE))
  k  <- sapply(fits, function(m) attr(logLik(m), "df")); n <- nrow(cc)
  ll <- sapply(fits, function(m) as.numeric(logLik(m)))
  aicc <- -2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1)
  w <- exp(-(aicc - min(aicc)) / 2)
  data.frame(model = 1:5, terms = cand_label, k = k, logLik = ll, AICc = aicc,
             delta_AICc = aicc - min(aicc), weight = w / sum(w),
             n_participants = length(unique(cc$ID)), n_sessions = n)
}
for (o in names(outcomes)) {
  a <- aicc_table(outcomes[[o]])
  cat(sprintf("\n%s (Table S%d)\n", out_label[[o]], match(o, names(outcomes))))
  print(r3(a), row.names = FALSE)
  write.csv(a, file.path(OUT_DIR, sprintf("tableS%d_aicc_%s.csv", match(o, names(outcomes)), o)),
            row.names = FALSE)
}

# ---- 4.3 Main models (Tables 2-4) ---------------------------------------------
# Model 3: y ~ drug * belief + session + NFC + (1 | participant). 4092 has no NFC
# score and is dropped by lmer (n = 80).
say("4.3  Main models (Tables 2-4): y ~ drug * belief + session + NFC")
f_main <- function(y, covars = "+ session + NFC_sum")
  as.formula(paste(y, "~ drug * belief", covars, "+ (1|ID)"))

fit_main <- function(data, y, covars = "+ session + NFC_sum") {
  m   <- lmer(f_main(y, covars), data, REML = FALSE)
  tab <- coef_table(m)
  # caffeine effect among those told caffeine: relevel belief
  d2 <- data; d2$belief <- relevel(d2$belief, "caffeine")
  sc <- summary(lmer(f_main(y, covars), d2, REML = FALSE))$coefficients["drugcaffeine", ]
  # BF01 for the drug x belief interaction (same rows)
  red <- lmer(update(f_main(y, covars), . ~ . - drug:belief), data[rownames(model.frame(m)), ], REML = FALSE)
  attr(tab, "info") <- data.frame(
    n_participants = n_part(m), n_sessions = nobs(m),
    caffeine_told_decaf_b = tab$b[tab$term == "Drug"], caffeine_told_decaf_p = tab$p[tab$term == "Drug"],
    caffeine_told_caffeine_b = sc[[1]], caffeine_told_caffeine_SE = sc[[2]], caffeine_told_caffeine_p = sc[[5]],
    BF01_interaction = exp((BIC(m) - BIC(red)) / 2))
  tab
}

main_tables <- list()
for (o in names(outcomes)) {
  tab <- fit_main(dat, outcomes[[o]]); info <- attr(tab, "info")
  main_tables[[o]] <- tab
  cat(sprintf("\nTable %d. %s (n = %d participants, %d sessions)\n", match(o, names(outcomes)) + 1,
              out_label[[o]], info$n_participants, info$n_sessions))
  print(r3(tab), row.names = FALSE)
  cat(sprintf("Caffeine effect | told caffeine: b = %.3f, SE = %.3f, p = %s;  BF01 (drug x belief) = %.2f\n",
              info$caffeine_told_caffeine_b, info$caffeine_told_caffeine_SE,
              fmt_p(info$caffeine_told_caffeine_p), info$BF01_interaction))
  write.csv(cbind(tab, info), file.path(OUT_DIR, sprintf("table%d_%s.csv", match(o, names(outcomes)) + 1, o)),
            row.names = FALSE)
}

# ---- 4.4 Bayes factors (Table 5) ----------------------------------------------
# Same sample and covariates as Tables 2-4. Comparisons:
#   Belief (incl. interaction): full model vs drug + session + NFC      -> BF01
#   Drug x belief:              full model vs drug + belief + session + NFC -> BF01
#   Caffeine (incl. interaction): full model vs belief + session + NFC  -> BF10
#   Main effects alone (additive model, i.e. without the interaction)    -> BF01 / BF10
say("4.4  Bayes factors (Table 5), BIC approximation")
bayes_rows <- function(y) {
  cc <- dat[complete.cases(dat[, c(y, "drug", "belief", "session", "NFC_sum")]), ]
  F  <- function(r) lmer(as.formula(paste(y, "~", r, "+ session + NFC_sum + (1|ID)")), cc, REML = FALSE)
  m  <- list(full = F("drug * belief"), add = F("drug + belief"), drug = F("drug"), belief = F("belief"))
  ns <- nrow(cc); np <- length(unique(cc$ID))
  bf <- function(a, b, n) exp((bic_n(m[[a]], n) - bic_n(m[[b]], n)) / 2)
  data.frame(
    effect    = c("Belief (incl. drug x belief)", "Drug x belief", "Caffeine (incl. drug x belief)",
                  "Belief (main effect, additive model)", "Caffeine (main effect, additive model)"),
    direction = c("BF01", "BF01", "BF10", "BF01", "BF10"),
    BF_n_sessions     = c(bf("full", "drug", ns), bf("full", "add", ns), 1 / bf("full", "belief", ns),
                          bf("add", "drug", ns), 1 / bf("add", "belief", ns)),
    BF_n_participants = c(bf("full", "drug", np), bf("full", "add", np), 1 / bf("full", "belief", np),
                          bf("add", "drug", np), 1 / bf("add", "belief", np)),
    n_participants = np, n_sessions = ns)
}
table5 <- do.call(rbind, lapply(names(outcomes), function(o) cbind(outcome = o, bayes_rows(outcomes[[o]]))))
wide5 <- reshape(table5[, c("outcome", "effect", "direction", "BF_n_sessions")],
                 idvar = c("effect", "direction"), timevar = "outcome", direction = "wide")
names(wide5) <- sub("^BF_n_sessions\\.", "", names(wide5))
print(wide5, row.names = FALSE, digits = 3)
write.csv(table5, file.path(OUT_DIR, "table5_bayes_factors.csv"), row.names = FALSE)

# ---- 4.5 Need for Cognition as moderator --------------------------------------
# Does NFC moderate the caffeine (or belief) effect? NFC continuous (centred on
# the participant mean) and as a median split; BF01 for adding the interaction.
say("4.5  Need for Cognition as moderator (n = 80)")
dn <- subset(dat, !is.na(NFC_sum))
nfc_id <- tapply(dn$NFC_sum, droplevels(dn$ID), `[`, 1)
dn$NFC_c  <- dn$NFC_sum - mean(nfc_id)
dn$NFC_hi <- factor(ifelse(dn$NFC_sum > median(nfc_id), "high", "low"), levels = c("low", "high"))
cat(sprintf("NFC median = %.1f (high: %d, low: %d participants)\n", median(nfc_id),
            sum(nfc_id > median(nfc_id)), sum(nfc_id <= median(nfc_id))))
nfc_rows <- list()
for (o in names(outcomes)) {
  y  <- outcomes[[o]]; dd <- dn[!is.na(dn[[y]]), ]
  g  <- function(m, t) summary(m)$coefficients[t, c(1, 5)]
  b0 <- lmer(as.formula(paste(y, "~ drug * belief + session + NFC_c + (1|ID)")), dd, REML = FALSE)
  bD <- update(b0, . ~ . + drug:NFC_c); bB <- update(b0, . ~ . + belief:NFC_c)
  m0 <- lmer(as.formula(paste(y, "~ drug * belief + session + NFC_hi + (1|ID)")), dd, REML = FALSE)
  mD <- update(m0, . ~ . + drug:NFC_hi); mB <- update(m0, . ~ . + belief:NFC_hi)
  nfc_rows[[o]] <- data.frame(outcome = o, n_participants = n_part(b0), n_sessions = nobs(b0),
    NFC_b = g(b0, "NFC_c")[[1]], NFC_p = g(b0, "NFC_c")[[2]],
    drug_x_NFC_b = g(bD, "drugcaffeine:NFC_c")[[1]], drug_x_NFC_p = g(bD, "drugcaffeine:NFC_c")[[2]],
    drug_x_NFC_BF01 = exp((BIC(bD) - BIC(b0)) / 2),
    belief_x_NFC_b = g(bB, "beliefcaffeine:NFC_c")[[1]], belief_x_NFC_p = g(bB, "beliefcaffeine:NFC_c")[[2]],
    belief_x_NFC_BF01 = exp((BIC(bB) - BIC(b0)) / 2),
    drug_x_NFCsplit_p = g(mD, "drugcaffeine:NFC_hihigh")[[2]],
    belief_x_NFCsplit_p = g(mB, "beliefcaffeine:NFC_hihigh")[[2]])
}
nfc_tab <- do.call(rbind, nfc_rows); rownames(nfc_tab) <- NULL
print(r3(nfc_tab), row.names = FALSE)
write.csv(nfc_tab, file.path(OUT_DIR, "nfc_moderation.csv"), row.names = FALSE)

# ---- 4.6 Sensitivity analyses -------------------------------------------------
#   S1  4092 included: NFC removed from the model (n = 81)
#   S2  3943 excluded (training d' < 0 in both sessions; 0 points in session 2)
#   S3  5351 coded as in merged_data.rds instead of the drink survey
#   S4  S1 + S2 + S3 combined
#   S5  d' only: forced 5-back sessions with d' < 0 kept
say("4.6  Sensitivity analyses")
dat_5351_md <- dat                                   # 5351 coded as in merged_data
i <- which(dat_5351_md$ID == "5351")
dat_5351_md$drug[i]   <- md$drug[match(key(dat$ID[i], dat$date[i]), key(md$ID, md$date))]
dat_5351_md$belief[i] <- md$belief[match(key(dat$ID[i], dat$date[i]), key(md$ID, md$date))]
dat_dneg <- dat; dat_dneg$dprime5 <- dat_dneg$forced_dprime
sens_spec <- list(
  main = list(label = "Main analysis (Tables 2-4)",              data = dat,          covars = "+ session + NFC_sum"),
  S1   = list(label = "S1: 4092 included, model without NFC",    data = dat,          covars = "+ session"),
  S2   = list(label = "S2: 3943 excluded",                       data = droplevels(subset(dat, ID != "3943")),
              covars = "+ session + NFC_sum"),
  S3   = list(label = "S3: 5351 coded as in merged_data",        data = dat_5351_md,  covars = "+ session + NFC_sum"),
  S4   = list(label = "S4: S1 + S2 + S3",                        data = droplevels(subset(dat_5351_md, ID != "3943")),
              covars = "+ session"),
  S5   = list(label = "S5: d' < 0 sessions kept (d' only)",      data = dat_dneg,     covars = "+ session + NFC_sum"))
sens <- list()
for (s in names(sens_spec)) for (o in names(outcomes)) {
  if (s == "S5" && o != "dprime") next
  sp  <- sens_spec[[s]]; tab <- fit_main(sp$data, outcomes[[o]], sp$covars); info <- attr(tab, "info")
  sens[[paste(s, o)]] <- cbind(analysis = s, label = sp$label, outcome = o, tab, info)
}
sens <- do.call(rbind, sens); rownames(sens) <- NULL
key_terms <- subset(sens, term %in% c("Drug", "Belief", "Drug x belief"))
key_terms$cell <- sprintf("%6.2f (%s)", key_terms$b, fmt_p(key_terms$p))
sw <- reshape(key_terms[, c("analysis", "outcome", "term", "cell")], idvar = c("outcome", "term"),
              timevar = "analysis", direction = "wide")
names(sw) <- sub("^cell\\.", "", names(sw))
print(sw, row.names = FALSE)
write.csv(sens, file.path(OUT_DIR, "sensitivity_analyses.csv"), row.names = FALSE)

# ---- 4.7 Johnson-Neyman: caffeine effect across NASA-TLX effort ---------------
# Exploratory. y ~ drug * effort + belief (effect-coded) + session (centred)
# + (1 | participant). Belief is effect-coded (-0.5 / +0.5) so that the caffeine
# effect is averaged over instructions. The simple effect of caffeine at effort
# m is b_drug + m * b_drug:effort, SE = sqrt(V11 + 2 m V13 + m^2 V33); it is
# significant where |estimate / SE| > t(.975, df), df = Satterthwaite df of the
# interaction. The Johnson-Neyman boundaries are the roots of
# (b1 + b3 m)^2 = t^2 (V11 + 2 m V13 + m^2 V33).
# 3411 has no NASA-TLX for session 2 (161 sessions).
say("4.7  Johnson-Neyman: caffeine effect across rated effort (Figure 5)")
dat$drug_n    <- as.integer(dat$drug == "caffeine")
dat$belief_c  <- as.integer(dat$belief == "caffeine") - 0.5
dat$session_c <- ifelse(dat$session == "session2", 0.5, -0.5)

johnson_neyman <- function(y, data = dat, covars = "", alpha = 0.05) {
  dd <- data[!is.na(data[[y]]) & !is.na(data$tlx_effort), ]
  m  <- lmer(as.formula(paste(y, "~ drug_n * tlx_effort + belief_c + session_c", covars, "+ (1|ID)")),
             dd, REML = FALSE)
  dd <- dd[rownames(model.frame(m)), ]
  co <- summary(m)$coefficients; V <- as.matrix(vcov(m))
  b1 <- co["drug_n", 1]; b3 <- co["drug_n:tlx_effort", 1]
  v11 <- V["drug_n", "drug_n"]; v33 <- V["drug_n:tlx_effort", "drug_n:tlx_effort"]
  v13 <- V["drug_n", "drug_n:tlx_effort"]
  df <- co["drug_n:tlx_effort", "df"]; tc <- qt(1 - alpha / 2, df)
  rng  <- range(dd$tlx_effort)
  grid <- data.frame(effort = seq(rng[1], rng[2], length.out = 400))
  grid$est <- b1 + b3 * grid$effort
  grid$se  <- sqrt(v11 + 2 * grid$effort * v13 + grid$effort^2 * v33)
  grid$lo  <- grid$est - tc * grid$se; grid$hi <- grid$est + tc * grid$se
  grid$sig <- grid$lo > 0 | grid$hi < 0
  A <- b3^2 - tc^2 * v33; B <- 2 * (b1 * b3 - tc^2 * v13); C <- b1^2 - tc^2 * v11
  disc  <- B^2 - 4 * A * C
  roots <- if (abs(A) > 1e-12 && disc >= 0) sort((-B + c(-1, 1) * sqrt(disc)) / (2 * A)) else numeric(0)
  inside <- roots[roots >= rng[1] & roots <= rng[2]]
  region <- if (!any(grid$sig)) "none in observed range" else if (all(grid$sig)) "whole observed range" else {
    r <- range(grid$effort[grid$sig]); sprintf("%.1f to %.1f", r[1], r[2]) }
  at <- function(q) { e <- b1 + b3 * q; s <- sqrt(v11 + 2 * q * v13 + q^2 * v33)
                      c(est = e, p = 2 * pt(-abs(e / s), df)) }
  q <- unname(quantile(dd$tlx_effort, c(.1, .5, .9)))
  list(grid = grid, roots = inside, obs = dd$tlx_effort,
       info = data.frame(outcome = y, n_participants = n_part(m), n_sessions = nobs(m),
                         drug_x_effort_b = b3, drug_x_effort_SE = co["drug_n:tlx_effort", 2],
                         drug_x_effort_p = co["drug_n:tlx_effort", 5], df = df,
                         jn_boundary = paste(round(inside, 1), collapse = ", "),
                         caffeine_effect_significant_for_effort = region,
                         effort_p10 = q[1], effect_p10 = at(q[1])[["est"]], p_p10 = at(q[1])[["p"]],
                         effort_median = q[2], effect_median = at(q[2])[["est"]], p_median = at(q[2])[["p"]],
                         effort_p90 = q[3], effect_p90 = at(q[3])[["est"]], p_p90 = at(q[3])[["p"]]))
}
jn_all <- lapply(outcomes, johnson_neyman)                                   # Figure 5 (n = 81)
dat80  <- droplevels(subset(dat, !is.na(NFC_sum)))
jn_tab <- rbind(
  cbind(sample = "All 81 (Figure 5)",          do.call(rbind, lapply(jn_all, `[[`, "info"))),
  cbind(sample = "n = 80 (4092 excluded)",     do.call(rbind, lapply(outcomes, function(y) johnson_neyman(y, dat80)$info))),
  cbind(sample = "n = 80, NFC as covariate",   do.call(rbind, lapply(outcomes, function(y) johnson_neyman(y, covars = "+ NFC_sum")$info))))
print(r3(jn_tab[, c("sample", "outcome", "n_sessions", "drug_x_effort_b", "drug_x_effort_p", "jn_boundary",
                    "caffeine_effect_significant_for_effort", "effect_median", "p_median",
                    "effect_p90", "p_p90")]), row.names = FALSE)
write.csv(jn_tab, file.path(OUT_DIR, "johnson_neyman_tlx_effort.csv"), row.names = FALSE)

# ---- 4.8 Told versus believed: within-person analysis -------------------------
# For participants who received caffeine in one session and decaf in the other
# and gave a drink rating in both: change in outcome (caffeine minus decaf
# session) regressed on change in caffeine rating. Intercept = caffeine effect
# at an unchanged rating; slope = association with believed caffeine.
say("4.8  Told versus believed: within-person change scores")
within <- do.call(rbind, lapply(split(dat, dat$ID), function(g) {
  if (nrow(g) != 2 || length(unique(g$drug)) != 2 || anyNA(g$rating)) return(NULL)
  cf <- g[g$drug == "caffeine", ]; dc <- g[g$drug == "decaf", ]
  data.frame(ID = as.character(cf$ID), group = cf$group, d_rating = cf$rating - dc$rating,
             d_AIP = cf$AIP - dc$AIP, d_winAmountTotal = cf$winAmountTotal - dc$winAmountTotal,
             d_dprime5 = cf$dprime5 - dc$dprime5)
}))
within_tab <- do.call(rbind, lapply(names(outcomes), function(o) {
  ww <- within[!is.na(within[[paste0("d_", outcomes[[o]])]]), ]
  f  <- summary(lm(as.formula(paste0("d_", outcomes[[o]], " ~ d_rating")), ww))$coefficients
  data.frame(outcome = o, n_participants = nrow(ww), intercept = f[1, 1], p_intercept = f[1, 4],
             slope = f[2, 1], p_slope = f[2, 4])
}))
print(r3(within_tab), row.names = FALSE)
write.csv(within_tab, file.path(OUT_DIR, "told_vs_believed_within.csv"), row.names = FALSE)

# ---- 4.9 Stroop: model selection and models ------------------------------------
# Same five candidate models and AICc procedure as for the COG-ED outcomes (4.2);
# the AICc-preferred model is reported. RT interference = proportional slowing on
# incongruent trials; accuracy interference = drop in proportion correct.
say("4.9  Stroop: AICc model selection and preferred models")
stroop_out <- c(RT = "stroop_RT_rel", acc = "stroop_acc")
stroop_label <- c(RT = "Stroop RT interference", acc = "Stroop accuracy interference")
stroop_tabs <- list()
for (s in names(stroop_out)) {
  y <- stroop_out[[s]]
  a <- aicc_table(y); best <- which.min(a$AICc)
  cat(sprintf("\n%s: AICc table\n", stroop_label[[s]])); print(r3(a), row.names = FALSE)
  m <- lmer(as.formula(paste(y, "~", candidates[best], "+ (1|ID)")), dat, REML = FALSE)
  tab <- coef_table(m)
  extra <- setdiff(rownames(summary(m)$coefficients), coef_names)   # caf, sex, age if selected
  if (length(extra)) {
    co <- summary(m)$coefficients[extra, , drop = FALSE]
    tab <- rbind(tab, data.frame(term = extra, b = co[, 1], SE = co[, 2], df = co[, 3], t = co[, 4],
                                 p = co[, 5], row.names = NULL))
  }
  cat(sprintf("Preferred model %d (%s): n = %d participants, %d sessions\n", best, cand_label[best],
              n_part(m), nobs(m)))
  print(r3(tab), row.names = FALSE)
  write.csv(a, file.path(OUT_DIR, sprintf("stroop_%s_aicc.csv", s)), row.names = FALSE)
  write.csv(cbind(model = best, n_participants = n_part(m), n_sessions = nobs(m), tab),
            file.path(OUT_DIR, sprintf("stroop_%s_model.csv", s)), row.names = FALSE)
  stroop_tabs[[s]] <- tab
}

# ---- 4.10 Stroop interference and forced 5-back d' ----------------------------
# Is inhibitory control (Stroop interference) related to sustained working-memory
# performance (forced 5-back d')? Sessions are nested in participants, so the
# association is split into
#   between-person: correlation of participant means (both sessions averaged)
#   within-person : repeated-measures correlation (Bakdash & Marusich, 2017),
#                   i.e. d' ~ participant + interference, r = sign(b) * sqrt(t^2 / (t^2 + df))
# and, for completeness, the Pearson correlation within each session.
# Higher interference = worse control, so a NEGATIVE r means that participants
# with more interference also had lower d'.
say("4.10  Stroop interference and forced 5-back d'")
corr_rows <- list()
for (s in names(stroop_out)) {
  x  <- stroop_out[[s]]
  dd <- dat[!is.na(dat[[x]]) & !is.na(dat$dprime5), ]
  pm <- aggregate(cbind(dd[[x]], dd$dprime5), list(ID = droplevels(dd$ID)), mean)
  names(pm)[2:3] <- c("interference", "dprime")
  pb <- cor.test(pm$interference, pm$dprime)
  sb <- suppressWarnings(cor.test(pm$interference, pm$dprime, method = "spearman"))
  two <- dd[ave(rep(1, nrow(dd)), dd$ID, FUN = length) == 2, ]
  rm  <- lm(as.formula(paste("dprime5 ~ droplevels(ID) +", x)), two)
  tr  <- summary(rm)$coefficients[x, ]
  r_rm <- sign(tr[["Estimate"]]) * sqrt(tr[["t value"]]^2 / (tr[["t value"]]^2 + rm$df.residual))
  ps <- lapply(c("session1", "session2"), function(k) { z <- dd[dd$session == k, ]; cor.test(z[[x]], z$dprime5) })
  corr_rows[[s]] <- data.frame(measure = stroop_label[[s]],
    between_r = unname(pb$estimate), between_CI_low = pb$conf.int[1], between_CI_high = pb$conf.int[2],
    between_p = pb$p.value, between_spearman_rho = unname(sb$estimate), between_spearman_p = sb$p.value,
    between_n = nrow(pm),
    within_r_rm = r_rm, within_p = tr[["Pr(>|t|)"]], within_df = rm$df.residual,
    within_n_participants = length(unique(two$ID)),
    session1_r = unname(ps[[1]]$estimate), session1_p = ps[[1]]$p.value, session1_n = ps[[1]]$parameter + 2,
    session2_r = unname(ps[[2]]$estimate), session2_p = ps[[2]]$p.value, session2_n = ps[[2]]$parameter + 2)
}
corr_tab <- do.call(rbind, corr_rows); rownames(corr_tab) <- NULL
print(r3(corr_tab), row.names = FALSE)
write.csv(corr_tab, file.path(OUT_DIR, "stroop_vs_dprime_correlations.csv"), row.names = FALSE)

# ---- 4.11 Heart rate and HRV (exploratory) --------------------------------------
# Monitoring was available for a subset of participants and these analyses were
# not preregistered. (a) Was the caffeine pharmacologically active? (b) Did the
# instruction (belief) change cardiac activity? (c) Is the cardiac response
# related to the COG-ED outcomes?
# Primary model: y ~ drug + belief + session + (1 | participant), REML; the
# drug x belief interaction is reported in addition. Bayes factors as in 4.4
# (BIC approximation, n = sessions).
say("4.11  Heart rate and HRV (exploratory)")
dat$belief_n <- as.integer(dat$belief == "caffeine")
hrv_rows <- list(); hrv_bf <- list(); hrv_paired <- list(); hrv_beh <- list()
for (v in c("HR", "logRMSSD")) {
  d <- droplevels(dat[!is.na(dat[[v]]), ])
  cat(sprintf("\n%s: %d sessions, %d participants\n", v, nrow(d), nlevels(d$ID)))
  m  <- lmer(as.formula(paste(v, "~ drug_n + belief_n + session + (1|ID)")), d)
  mi <- lmer(as.formula(paste(v, "~ drug_n * belief_n + session + (1|ID)")), d)
  for (nm in c("main", "interaction")) {
    co <- summary(if (nm == "main") m else mi)$coefficients
    hrv_rows[[paste(v, nm)]] <- data.frame(outcome = v, model = nm, term = rownames(co), b = co[, 1],
      SE = co[, 2], df = co[, 3], t = co[, 4], p = co[, 5], n_sessions = nrow(d),
      n_participants = nlevels(d$ID), row.names = NULL)
  }
  print(r3(subset(do.call(rbind, hrv_rows), outcome == v & model == "main")[, c("term", "b", "SE", "df", "t", "p")]),
        row.names = FALSE)
  # Bayes factors (ML fits on the same rows)
  F <- function(r) lmer(as.formula(paste(v, "~", r, "+ (1|ID)")), d, REML = FALSE)
  full <- F("drug_n + belief_n + session")
  hrv_bf[[v]] <- data.frame(outcome = v,
    BF01_belief = exp((BIC(full) - BIC(F("drug_n + session"))) / 2),
    BF10_drug   = 1 / exp((BIC(full) - BIC(F("belief_n + session"))) / 2))
  # paired caffeine - decaf contrast (participants with both drinks)
  w <- do.call(rbind, lapply(split(d, d$ID), function(g)
    if (nrow(g) == 2 && length(unique(g$drug_n)) == 2)
      data.frame(cf = g[[v]][g$drug_n == 1], dc = g[[v]][g$drug_n == 0]) else NULL))
  tt <- t.test(w$cf, w$dc, paired = TRUE)
  hrv_paired[[v]] <- data.frame(outcome = v, n_participants = nrow(w), mean_diff = mean(w$cf - w$dc),
    CI_low = tt$conf.int[1], CI_high = tt$conf.int[2], t = unname(tt$statistic), df = unname(tt$parameter),
    p = tt$p.value, dz = mean(w$cf - w$dc) / sd(w$cf - w$dc))
  # cardiac measure as predictor of the COG-ED outcomes
  for (o in names(outcomes)) {
    dd <- d[!is.na(d[[outcomes[[o]]]]), ]
    mb <- lmer(as.formula(paste(outcomes[[o]], "~", v, "+ drug_n + session + (1|ID)")), dd)
    cb <- summary(mb)$coefficients[v, ]
    hrv_beh[[paste(v, o)]] <- data.frame(predictor = v, outcome = o, b = cb[[1]], SE = cb[[2]],
                                         p = cb[[5]], n_sessions = nrow(dd))
  }
}
hrv_tab <- do.call(rbind, hrv_rows); rownames(hrv_tab) <- NULL
cat("\nBayes factors:\n");                    print(r3(do.call(rbind, hrv_bf)), row.names = FALSE)
cat("\nPaired caffeine - decaf:\n");          print(r3(do.call(rbind, hrv_paired)), row.names = FALSE)
cat("\nCardiac measure -> COG-ED outcome:\n"); print(r3(do.call(rbind, hrv_beh)), row.names = FALSE)
write.csv(hrv_tab, file.path(OUT_DIR, "hrv_models.csv"), row.names = FALSE)
write.csv(merge(do.call(rbind, hrv_bf), do.call(rbind, hrv_paired), by = "outcome"),
          file.path(OUT_DIR, "hrv_bayes_and_paired.csv"), row.names = FALSE)
write.csv(do.call(rbind, hrv_beh), file.path(OUT_DIR, "hrv_vs_cogED.csv"), row.names = FALSE)

# ---- 4.12 Training-phase d' per n-back level (supplementary) -------------------
# Training precedes the choice phase (and therefore the forced 5-back). d' per
# level as computed by Inquisit (rates of 0 or 1 -> z = -6 / +6, so values near or
# above 8 mean error-free performance).
# (a) descriptives per level, by session and drink received;
# (b) main model per level (drug * belief + session + NFC), as for Tables 2-4.
say("4.12  Training-phase d' per n-back level")
train_vars <- c(`2-back` = "train_dprime_N2", `3-back` = "train_dprime_N3", `4-back` = "train_dprime_N4",
                `5-back` = "train_dprime_N5", `6-back` = "train_dprime_N6", `Mean 2-6` = "train_dprime_mean")
tr_desc <- do.call(rbind, lapply(names(train_vars), function(lv) {
  v <- train_vars[[lv]]
  do.call(rbind, lapply(c("session1", "session2"), function(s) {
    g <- dat[dat$session == s & !is.na(dat[[v]]), ]
    cell <- function(x) c(n = length(x), M = mean(x), SD = sd(x), Mdn = median(x),
                          pct_errorfree = 100 * mean(x >= 6))
    a <- cell(g[[v]]); dc <- cell(g[[v]][g$drug == "decaf"]); cf <- cell(g[[v]][g$drug == "caffeine"])
    data.frame(level = lv, session = s,
               n = a[["n"]], M = a[["M"]], SD = a[["SD"]], Mdn = a[["Mdn"]], pct_dprime_ge6 = a[["pct_errorfree"]],
               decaf_n = dc[["n"]], decaf_M = dc[["M"]], decaf_SD = dc[["SD"]],
               caffeine_n = cf[["n"]], caffeine_M = cf[["M"]], caffeine_SD = cf[["SD"]])
  }))
}))
print(r3(tr_desc), row.names = FALSE)
write.csv(tr_desc, file.path(OUT_DIR, "training_dprime_by_session.csv"), row.names = FALSE)
tr_mod <- do.call(rbind, lapply(names(train_vars), function(lv) {
  tab <- fit_main(dat, train_vars[[lv]]); inf <- attr(tab, "info")
  cbind(level = lv, tab, n_participants = inf$n_participants, n_sessions = inf$n_sessions,
        caffeine_told_caffeine_b = inf$caffeine_told_caffeine_b,
        caffeine_told_caffeine_p = inf$caffeine_told_caffeine_p)
}))
key_tr <- subset(tr_mod, term %in% c("Drug", "Belief", "Drug x belief", "Session"))
key_tr$cell <- sprintf("%5.2f (%s)", key_tr$b, fmt_p(key_tr$p))
print(reshape(key_tr[, c("level", "term", "cell")], idvar = "level", timevar = "term", direction = "wide"),
      row.names = FALSE)
write.csv(tr_mod, file.path(OUT_DIR, "training_dprime_models.csv"), row.names = FALSE)

# ---- 4.13 Points won adjusted for the AIP (supplementary) ----------------------
# Is the caffeine effect on points won (effort expended) more than its effect on
# effort valuation? Main model for points won with the session's AIP added.
say("4.13  Points won adjusted for the average indifference point")
r_aip_win <- c(session = cor(dat$AIP, dat$winAmountTotal))
pm_aw <- aggregate(cbind(AIP, winAmountTotal) ~ ID, dat, mean)
r_aip_win["between"] <- cor(pm_aw$AIP, pm_aw$winAmountTotal)
two_aw <- dat[ave(rep(1, nrow(dat)), dat$ID, FUN = length) == 2, ]
rm_aw  <- lm(winAmountTotal ~ droplevels(ID) + AIP, two_aw)
t_aw   <- summary(rm_aw)$coefficients["AIP", "t value"]
r_aip_win["within"] <- sign(t_aw) * sqrt(t_aw^2 / (t_aw^2 + rm_aw$df.residual))
cat(sprintf("Correlation AIP - points won: sessions r = %.2f; between participants r = %.2f; within participants r_rm = %.2f\n",
            r_aip_win[["session"]], r_aip_win[["between"]], r_aip_win[["within"]]))
win_unadj <- fit_main(dat, "winAmountTotal")
win_adj   <- fit_main(dat, "winAmountTotal", covars = "+ session + NFC_sum + AIP")
info_adj  <- attr(win_adj, "info")
co_aip <- summary(lmer(f_main("winAmountTotal", "+ session + NFC_sum + AIP"), dat, REML = FALSE))$coefficients["AIP", ]
win_adj <- rbind(win_adj, data.frame(term = "AIP", b = co_aip[[1]], SE = co_aip[[2]], df = co_aip[[3]],
                                     t = co_aip[[4]], p = co_aip[[5]]))
attr(win_adj, "info") <- info_adj
cat("\nPoints won, main model (Table 3):\n"); print(r3(win_unadj), row.names = FALSE)
cat("\nPoints won, main model + AIP:\n");     print(r3(win_adj), row.names = FALSE)
cat(sprintf("Caffeine | told caffeine (adjusted): b = %.2f, p = %s; n = %d participants, %d sessions\n",
            attr(win_adj, "info")$caffeine_told_caffeine_b, fmt_p(attr(win_adj, "info")$caffeine_told_caffeine_p),
            attr(win_adj, "info")$n_participants, attr(win_adj, "info")$n_sessions))
write.csv(rbind(cbind(model = "Main model (Table 3)", win_unadj, attr(win_unadj, "info")),
                cbind(model = "Main model + AIP", win_adj, attr(win_adj, "info"))),
          file.path(OUT_DIR, "points_won_adjusted_for_AIP.csv"), row.names = FALSE)
write.csv(data.frame(correlation = names(r_aip_win), r = unname(r_aip_win)),
          file.path(OUT_DIR, "AIP_points_won_correlation.csv"), row.names = FALSE)


# =============================================================================
# STEP 5. FIGURES
# =============================================================================
say("STEP 5  Figures")
base_theme <- theme_classic(base_size = 9) +
  theme(plot.title = element_text(size = 9, face = "bold"),
        plot.subtitle = element_text(size = 7.5),
        strip.background = element_blank(),
        strip.text = element_text(size = 8.5, face = "bold", hjust = 0))
drink_fill <- c(Decaf = LIGHT_BROWN, Caffeine = DARK_BROWN)
p_line <- function(o) {                       # p-values of the main model for a subtitle
  x <- main_tables[[o]]
  sprintf("Drug p %s; belief p %s;\ndrug x belief p %s", fmt_p(x$p[x$term == "Drug"]),
          fmt_p(x$p[x$term == "Belief"]), fmt_p(x$p[x$term == "Drug x belief"]))
}

# ---- Figure 2-4: violin plots by session --------------------------------------
pv <- dat
pv$Told    <- factor(ifelse(pv$belief == "caffeine", "Told caffeine", "Told decaf"),
                     levels = c("Told decaf", "Told caffeine"))
pv$Drink   <- factor(ifelse(pv$drug == "caffeine", "Caffeine", "Decaf"), levels = c("Decaf", "Caffeine"))
pv$Session <- factor(ifelse(pv$session == "session1", "Session 1", "Session 2"))
pd <- position_dodge(width = 0.8)
ci95 <- function(v) { v <- v[!is.na(v)]; m <- mean(v)
  h <- if (length(v) > 1) qt(.975, length(v) - 1) * sd(v) / sqrt(length(v)) else NA
  data.frame(y = m, ymin = m - h, ymax = m + h) }

violin <- function(o, ylab, title) {
  y  <- outcomes[[o]]; dd <- pv[!is.na(pv[[y]]), ]
  ns <- aggregate(dd[[y]], list(Told = dd$Told, Drink = dd$Drink, Session = dd$Session), length)
  ggplot(dd, aes(Told, .data[[y]], fill = Drink)) +
    geom_violin(position = pd, width = 0.75, alpha = 0.55, colour = NA, trim = TRUE) +
    geom_point(aes(group = Drink), colour = "grey15", size = 0.55, alpha = 0.45,
               position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.8, seed = 1)) +
    stat_summary(fun.data = ci95, geom = "errorbar", position = pd, width = 0.12, linewidth = 0.5) +
    stat_summary(fun = mean, geom = "point", position = pd, size = 2.2, shape = 21,
                 colour = "black", stroke = 0.8) +
    geom_text(data = ns, aes(x = Told, y = -Inf, label = x, group = Drink), position = pd,
              vjust = -0.5, size = 2.5, inherit.aes = FALSE) +
    facet_wrap(~ Session, ncol = 1) +
    scale_y_continuous(expand = expansion(mult = c(0.12, 0.05))) +
    scale_fill_manual(values = drink_fill, name = "Drink received") +
    labs(x = NULL, y = ylab, title = title, subtitle = p_line(o)) +
    base_theme + theme(legend.position = "bottom")
}
fig_v <- (violin("AIP", "Average indifference point", "a  Effort valuation") |
          violin("win", "Total points won", "b  Effort expended") |
          violin("dprime", "Forced 5-back d'", "c  Sustained performance")) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")
fig_v <- fig_v + plot_annotation(
  caption = paste0("Violins: distribution of sessions; small points: sessions; large points and bars: mean and 95% CI.\n",
                   "Numbers at the bottom: sessions per group. p values from the main model over both sessions ",
                   "(n = 80; one participant without NFC data).\nPanel c excludes two sessions with d' < 0."),
  theme = theme(plot.caption = element_text(size = 7, hjust = 0)))
ggsave(file.path(FIG_DIR, "figure_cogED_violins.png"), fig_v, width = 7.2, height = 6.6, dpi = 400, device = PNG)

# ---- Figure 5: NASA-TLX and Johnson-Neyman ------------------------------------
tlx_panel <- function(v, ylab, title) {
  dd <- pv[!is.na(pv[[v]]), ]
  s  <- aggregate(dd[[v]], list(Told = dd$Told, Drink = dd$Drink),
                  function(x) c(m = mean(x), se = sd(x) / sqrt(length(x))))
  s  <- data.frame(s[, 1:2], m = s$x[, "m"], se = s$x[, "se"])
  s$Told <- factor(sub("Told ", "", s$Told), levels = c("decaf", "caffeine"), labels = c("Decaf", "Caffeine"))
  pdl <- position_dodge(width = 0.12)
  ggplot(s, aes(Told, m, colour = Drink, group = Drink)) +
    geom_line(position = pdl, linewidth = 0.9) +
    geom_errorbar(aes(ymin = m - se, ymax = m + se), width = 0.12, position = pdl, linewidth = 0.6) +
    geom_point(position = pdl, size = 2.6) +
    scale_colour_manual(values = drink_fill, name = "Drink received") +
    labs(x = "Told", y = ylab, title = title) + base_theme
}
jn_panel <- function(r, ylab, title, legend = FALSE) {
  g <- r$grid
  g$run    <- cumsum(c(1, diff(g$sig) != 0))
  g$Region <- factor(ifelse(g$sig, "CI excludes 0", "CI includes 0"), levels = c("CI excludes 0", "CI includes 0"))
  set.seed(1); rug_x <- r$obs + runif(length(r$obs), -0.15, 0.15)   # spread tied integer ratings
  p <- ggplot(g, aes(effort)) +
    geom_hline(yintercept = 0, linewidth = 0.4, colour = "grey40") +
    geom_ribbon(aes(ymin = lo, ymax = hi, fill = Region, group = run), alpha = 0.6) +
    geom_line(aes(y = est), colour = DARK_BROWN, linewidth = 0.9) +
    geom_rug(data = data.frame(effort = rug_x), aes(x = effort), inherit.aes = FALSE,
             sides = "b", alpha = 0.35, length = unit(0.03, "npc")) +
    scale_fill_manual(values = c(`CI excludes 0` = DARK_BROWN, `CI includes 0` = LIGHT_BROWN),
                      limits = c("CI excludes 0", "CI includes 0"), name = "95% CI of the caffeine effect:") +
    labs(x = "NASA-TLX effort rating (1-21)", y = ylab, title = title,
         subtitle = sprintf("Caffeine x effort b = %.3f, p = %s", r$info$drug_x_effort_b,
                            fmt_p(r$info$drug_x_effort_p))) +
    base_theme + theme(legend.position = if (legend) "bottom" else "none")
  if (length(r$roots)) p <- p + geom_vline(xintercept = r$roots, linetype = "dashed", linewidth = 0.4)
  p
}
top5 <- (tlx_panel("tlx_effort", "NASA-TLX effort", "a  Rated effort") |
         tlx_panel("tlx_frustration", "NASA-TLX frustration", "b  Rated frustration") |
         guide_area()) + plot_layout(guides = "collect", widths = c(1, 1, 0.7))
bottom5 <- (jn_panel(jn_all$AIP, "Caffeine effect on AIP", "c  Effort valuation", legend = TRUE) |
            jn_panel(jn_all$win, "Caffeine effect on points won", "d  Effort expended") |
            jn_panel(jn_all$dprime, "Caffeine effect on d'", "e  Sustained performance")) +
  plot_layout(guides = "collect") + plot_annotation(theme = theme(legend.position = "bottom"))
fig5 <- wrap_elements(full = top5) / wrap_elements(full = bottom5) + plot_layout(heights = c(1, 1.25))
fig5 <- fig5 + plot_annotation(
  caption = paste0("a, b: mean +/- SE over sessions (", sum(!is.na(dat$tlx_effort)), " sessions, ",
                   length(unique(dat$ID[!is.na(dat$tlx_effort)])), " participants).\n",
                   "c-e: caffeine minus decaf (line), averaged over instructions, from y ~ drug x effort + belief + session + (1 | participant).\n",
                   "Dashed line: Johnson-Neyman boundary; ticks: observed ratings. Panel e excludes two sessions with d' < 0."),
  theme = theme(plot.caption = element_text(size = 7, hjust = 0)))
ggsave(file.path(FIG_DIR, "figure5_tlx_johnson_neyman.png"), fig5, width = 7.2, height = 6.2, dpi = 400, device = PNG)

# ---- Supplementary figure: told versus believed --------------------------------
GROUP_COL <- c(honesty = "#1b9e77", deception = "#d95f02")
told_panel <- function(o, ylab, tag) {
  y <- outcomes[[o]]; dd <- pv[!is.na(pv[[y]]), ]
  s <- do.call(rbind, lapply(split(dd, list(dd$Told, dd$Drink)), function(g) {
    ci <- ci95(g[[y]])
    data.frame(Told = g$Told[1], Drink = g$Drink[1], m = ci$y, lo = ci$ymin, hi = ci$ymax)
  }))
  pdt <- position_dodge(width = 0.25)
  ggplot(s, aes(Told, m, colour = Drink, group = Drink)) +
    geom_point(data = dd, aes(Told, .data[[y]], colour = Drink), inherit.aes = FALSE, alpha = 0.3, size = 0.5,
               position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.25, seed = 1)) +
    geom_line(position = pdt, linewidth = 0.6) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.1, position = pdt, linewidth = 0.5) +
    geom_point(position = pdt, size = 1.9) +
    scale_colour_manual(values = drink_fill, name = "Drink received") +
    labs(x = NULL, y = ylab, title = tag, subtitle = p_line(o)) + base_theme
}
believed_panel <- function(o, ylab, tag) {
  y  <- paste0("d_", outcomes[[o]]); ww <- within[!is.na(within[[y]]), ]
  set.seed(2); ww$xj <- ww$d_rating + runif(nrow(ww), -0.12, 0.12)
  f <- within_tab[within_tab$outcome == o, ]
  ggplot(ww, aes(d_rating, .data[[y]])) +
    geom_hline(yintercept = 0, colour = "grey60", linewidth = 0.3, linetype = "dotted") +
    geom_vline(xintercept = 0, colour = "grey60", linewidth = 0.3, linetype = "dotted") +
    geom_smooth(method = "lm", formula = y ~ x, colour = "grey20", fill = "grey75", linewidth = 0.6, alpha = 0.5) +
    geom_point(aes(x = xj, colour = group), size = 0.9, alpha = 0.8) +
    scale_colour_manual(values = GROUP_COL, name = "Group") +
    labs(x = "Change in caffeine rating\n(caffeine - decaf session)", y = ylab, title = tag,
         subtitle = sprintf("slope p = %s\nintercept p = %s\nn = %d",
                            fmt_p(f$p_slope), fmt_p(f$p_intercept), f$n_participants)) + base_theme
}
row_told <- (told_panel("AIP", "Average indifference point", "a") | told_panel("win", "Points won", "b") |
             told_panel("dprime", "Forced 5-back d'", "c")) + plot_layout(guides = "collect")
row_bel  <- (believed_panel("AIP", "Change in AIP", "d") | believed_panel("win", "Change in points won", "e") |
             believed_panel("dprime", "Change in d'", "f")) + plot_layout(guides = "collect")
fig_tb <- wrap_elements(full = row_told) / wrap_elements(full = row_bel) +
  plot_annotation(caption = paste0("a-c: what participants were told; mean and 95% CI, sessions as faint points; ",
                                   "p values from the main model.\nd-f: what participants believed; within-person ",
                                   "change from the decaf to the caffeine session, OLS line with 95% CI."),
                  theme = theme(plot.caption = element_text(size = 7, hjust = 0)))
ggsave(file.path(FIG_DIR, "figureS_told_vs_believed.png"), fig_tb, width = 7.2, height = 6.0, dpi = 400, device = PNG)

# ---- Supplementary figure: Stroop interference vs forced 5-back d' -------------
# Participant means (both sessions averaged); OLS line with 95% CI.
stroop_panel <- function(s, xlab, tag) {
  x  <- stroop_out[[s]]; dd <- dat[!is.na(dat[[x]]) & !is.na(dat$dprime5), ]
  pm <- aggregate(cbind(interference = dd[[x]], dprime = dd$dprime5), list(ID = droplevels(dd$ID)), mean)
  ct <- corr_tab[corr_tab$measure == stroop_label[[s]], ]
  ggplot(pm, aes(interference, dprime)) +
    geom_smooth(method = "lm", formula = y ~ x, colour = DARK_BROWN, fill = LIGHT_BROWN, linewidth = 0.7, alpha = 0.5) +
    geom_point(colour = DARK_BROWN, size = 1.3, alpha = 0.8) +
    labs(x = xlab, y = "Forced 5-back d' (participant mean)", title = tag,
         subtitle = sprintf("between: r = %.2f, p = %s (n = %d)\nwithin: r = %.2f, p = %s",
                            ct$between_r, fmt_p(ct$between_p), ct$between_n,
                            ct$within_r_rm, fmt_p(ct$within_p))) + base_theme
}
fig_st <- (stroop_panel("RT", "Stroop RT interference\n(incongruent - congruent) / congruent", "a") |
           stroop_panel("acc", "Stroop accuracy interference\n(congruent - incongruent proportion correct)", "b")) +
  plot_annotation(caption = paste0("Points: participant means over both sessions. Between: Pearson r of participant means; ",
                                   "within: repeated-measures r.\nForced 5-back sessions with d' < 0 excluded."),
                  theme = theme(plot.caption = element_text(size = 7, hjust = 0)))
ggsave(file.path(FIG_DIR, "figureS_stroop_vs_dprime.png"), fig_st, width = 7.2, height = 3.6, dpi = 400, device = PNG)

# ---- Manuscript figures: violin plots in the style of the original figures ------
# R re-implementation of the manuscript's Python figures (trondheim_figs.ipynb,
# matplotlib/seaborn), drawn from the corrected data of the Tables 2-4 sample:
# n = 80 (4092, without NFC, excluded); d' without the two sessions with d' < 0.
# One figure per outcome, session 1 and session 2 side by side (each panel
# 2.4 x 2.4 in, as in the notebook).
#   x axis : what participants were told (Decaf | Caffeine)
#   within each told group: left violin = decaf received (light brown),
#                           right violin = caffeine received (dark brown)
#   violins: kernel density cut at the data range (seaborn cut = 0), Scott's
#            bandwidth (seaborn default), maximum width 0.5, grey outline
#   white bar = median; white points = sessions (normal jitter, SD 0.02)
#   AIP is plotted as in the notebook, i.e. the mean of the four indifference
#   points (aveIP x 1.25; AIP_mean4 here).
FONT_FAMILY <- local({ f <- unique(systemfonts::system_fonts()$family)
  if ("Arial" %in% f) "Arial" else if ("Liberation Sans" %in% f) "Liberation Sans" else "sans" })
MS_LIGHT <- "#D9C2A7"; MS_DARK <- "#A67B5B"; MS_EDGE <- "#5F5F5F"
X_POS <- c(dd = 0.7, dc = 1.3, cd = 2.2, cc = 2.8)   # told-decaf/drink-decaf, told-decaf/drink-caffeine, ...

ms_violin_panel <- function(d, y, ylab, ylim, ybreaks, title, show_ylab = TRUE, seed = 1) {
  set.seed(seed)
  grp <- list(dd = d[d$belief == "decaf"    & d$drug == "decaf", y],
              dc = d[d$belief == "decaf"    & d$drug == "caffeine", y],
              cd = d[d$belief == "caffeine" & d$drug == "decaf", y],
              cc = d[d$belief == "caffeine" & d$drug == "caffeine", y])
  grp  <- lapply(grp, function(v) v[!is.na(v)])
  fill <- c(dd = MS_LIGHT, dc = MS_DARK, cd = MS_LIGHT, cc = MS_DARK)
  xl <- c(0.35, 3.15)                                 # data x range
  ox <- 0.07 * diff(xl); oy <- 0.07 * diff(ylim)      # seaborn despine(offset = 10)
  p <- ggplot() + coord_cartesian(xlim = c(xl[1] - ox, xl[2]), ylim = c(ylim[1] - oy, ylim[2]),
                                  expand = FALSE, clip = "off")
  for (k in names(grp)) {
    v <- grp[[k]]
    if (length(v) < 2) next
    pts <- data.frame(x = X_POS[[k]], y = v)
    p <- p +
      geom_violin(data = pts, aes(x = x, y = y), fill = fill[[k]], colour = MS_EDGE, linewidth = 0.45,
                  width = 0.5, trim = TRUE, scale = "width", bw = sd(v) * length(v)^(-1/5)) +
      annotate("segment", x = X_POS[[k]] - 0.15, xend = X_POS[[k]] + 0.15,
               y = median(v), yend = median(v), colour = "white", linewidth = 0.95) +
      geom_point(data = transform(pts, x = x + rnorm(length(v), 0, 0.02)), aes(x = x, y = y),
                 colour = "white", alpha = 0.5, size = 1.9, stroke = 0)
  }
  p +   # offset axis lines, as seaborn's despine(offset = 10)
    annotate("segment", x = xl[1] - ox, xend = xl[1] - ox, y = ylim[1], yend = ylim[2], linewidth = 0.4) +
    annotate("segment", x = xl[1], xend = xl[2], y = ylim[1] - oy, yend = ylim[1] - oy, linewidth = 0.4) +
    scale_x_continuous(breaks = c(1, 2.5), labels = c("Decaf", "Caffeine")) +
    scale_y_continuous(breaks = ybreaks) +
    labs(x = NULL, y = if (show_ylab) ylab else NULL, title = title) +
    theme_classic(base_size = 10, base_family = FONT_FAMILY) +
    theme(axis.line = element_blank(), axis.ticks = element_line(linewidth = 0.4, colour = "black"),
          axis.text = element_text(colour = "black", size = 10), axis.title.y = element_text(size = 10),
          plot.title = element_text(size = 10, hjust = 0.5), plot.margin = margin(6, 8, 6, 6))
}

d80 <- droplevels(subset(dat, !is.na(NFC_sum)))      # Tables 2-4 sample (n = 80)
ms_figs <- list(
  AIP    = list(y = "AIP_mean4",      ylab = "Average Indifference Point", ylim = c(-0.05, 2.15), br = 0:2,
                file = "figure_manuscript_AIP.png"),
  win    = list(y = "winAmountTotal", ylab = "Total Win Amount",          ylim = c(-2, 51),      br = seq(0, 50, 10),
                file = "figure_manuscript_winamount.png"),
  dprime = list(y = "dprime5",        ylab = "D-prime",                   ylim = c(-0.3, 8.7),   br = seq(0, 8, 2),
                file = "figure_manuscript_dprime.png"))
for (o in names(ms_figs)) {
  s <- ms_figs[[o]]
  p1 <- ms_violin_panel(subset(d80, session == "session1"), s$y, s$ylab, s$ylim, s$br, "Session 1", seed = 1)
  p2 <- ms_violin_panel(subset(d80, session == "session2"), s$y, s$ylab, s$ylim, s$br, "Session 2",
                        show_ylab = FALSE, seed = 2)
  ggsave(file.path(FIG_DIR, s$file), p1 | p2, width = 4.8, height = 2.4, dpi = 600, device = PNG)
}
cat(sprintf("Manuscript violin figures: n = %d participants; sessions per figure: AIP %d, win %d, d' %d\n",
            nlevels(d80$ID), sum(!is.na(d80$AIP_mean4)), sum(!is.na(d80$winAmountTotal)), sum(!is.na(d80$dprime5))))

say("Done")
cat("Tables written to", OUT_DIR, ":\n "); cat(list.files(OUT_DIR), sep = "\n ")
cat("\nFigures written to", FIG_DIR, ":\n "); cat(list.files(FIG_DIR), sep = "\n ")
cat("\n"); print(sessionInfo()$otherPkgs[c("lme4", "lmerTest", "ggplot2", "patchwork")] |>
                   sapply(function(p) p$Version))
