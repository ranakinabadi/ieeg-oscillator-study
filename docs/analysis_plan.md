# Analysis plan (fixed 14 Dec 2026, before any feature-versus-SOZ contrast was computed)

Status when written: data audited and verified; SOZ labels, seizure times, windows, features and channel screens built and
checked on counts only. No SOZ-vs-rest comparison of any feature had been computed. Any later change goes in the
deviation log at the end, with date and reason.

## Question
Within the same electrode group, do SOZ contacts differ from non-SOZ contacts in pre-ictal baseline activity, and does a
Kuramoto-type coupling estimate separate them better than standard synchrony (wPLI)? Exploratory pilot, not a clinical claim.

## Data
OpenNeuro ds003029, CC0. v1.0.7 for everything except `sub-umf002..005` `.eeg` files, taken from snapshot v1.0.0
(v1.0.1-v1.0.7 contain truncated copies; sizes, MD5 and header consistency verified). Public centers: NIH (`pt`), JHH (`jh`),
UMMC (`ummc`), UMF (`umf`). Labels: `sourcedata/clinical_data_summary.xlsx`, columns `soz_contacts`; 34 of 35 patients labelled.

## Windows and preprocessing
Baseline window = [2 s, ref - 10 s], at most 60 s, at least 20 s. ref = earliest trusted EEG onset, or the JHH `SZ EVENT`
time (meaning undocumented; the guard band protects against onset uncertainty). 250 Hz, 60 Hz notch, reference as recorded (raw).
Group = letters of the contact name. Reference sensitivity: group-CAR, global CAR.

## Channels
Primary: label-blind signal screen (drops zero-variance channels and channels with log10 variance more than
max(3.5 robust SD, 0.5) from the recording median). Sensitivity: the dataset's own `bad` flags (`status_good`).
Known: at UMMC the screen removes 63% of non-SOZ vs 7% of SOZ contacts (other centers: equal rates).

## Features (per channel, baseline window)
log10 band power and relative power (theta 4-8, alpha 8-13, beta 13-30, gamma 30-80 Hz), total log power, line length;
within-group node strength of PLV, wPLI and (groups of at most 20 channels) Kuramoto-regression coupling. Coupling was
validated on simulated data only (works for sparse coupling with at least 20-60 s of data; degrades with dense coupling).

## Evaluation (scripts/evaluate_soz.py)
Unit = (subject, run, group) with at least 2 SOZ and 2 non-SOZ retained channels. Patient AUROC = weighted mean of unit AUROCs.
Direction by leave-one-patient-out orientation. Null: contiguity-preserving circular shift of SOZ labels within group
(shift null gave 7% false positives vs 30% for a free shuffle on smooth simulated features). Inference unit = patient.
Bootstrap CI over patients. One-sided p for oriented AUROC > 0.5; BH-FDR over all features (exploratory).

## Primary analysis
Population: success-outcome (S) patients with at least one unit. Data: all four centers, raw reference, signal screen.
Contrast: delta_b = oriented AUROC(coupling_b) - oriented AUROC(wPLI_b) for b in {theta, alpha, beta, gamma}, restricted to
units where both exist; two-sided shift-null p; Holm across the 4 bands; alpha = 0.05.
The oscillator estimator "adds value" only if at least one band has Holm p < 0.05 with delta > 0 and a bootstrap CI excluding 0.
Otherwise the result is reported as null. Nothing else is claimed as confirmatory.

## Secondary and sensitivity analyses (all reported, none selected after the fact)
F patients; all labelled patients; per center; without UMMC; channel version `status_good`; reference group-CAR / global CAR;
without runs flagged for 60 Hz noise (> 10% of 1-80 Hz power); without gamma; guard band 5 s and 20 s.
Conclusions that differ across these are stated as fragile.

## Known limitations
Small sample (S: 17 patients with units); SOZ labels are clinical hypotheses (early-onset vs spread undefined); pre-ictal
baseline is not interictal; reference is undocumented; no electrode coordinates (grid geometry unknown, groups by name);
JHH and NIH onsets from free text; bad-channel/variance asymmetry at UMMC.

## Deviation log
- 14 Dec 2026, after the first results: added output only (raw unoriented patient AUROCs, direction counts, paired patient values). No statistic, threshold or decision rule changed.
  Observation recorded: leave-one-patient-out orientation can give mean oriented AUROC far below 0.5 when patients are split between positive and negative effects (e.g. relpow_beta 0.241), so for heterogeneous features the oriented mean is a biased effect size and the paired delta can be inflated by a partner feature sitting below 0.5. The pre-declared decision rule is applied as written.
- 14 Dec 2026, after the first results: one robustness analysis NOT in the original sensitivity list is added and labelled exploratory:
  `--min-per-class 3` (units need at least 3 SOZ and 3 non-SOZ channels), because per-patient AUROCs of exactly 0 or 1 occur for patients with
  very small units. It cannot change the primary conclusion. All other planned sensitivity analyses are run as listed.
