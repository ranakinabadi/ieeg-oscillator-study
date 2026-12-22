# Baseline power, synchrony and oscillator coupling around the seizure onset zone in public iEEG (ds003029)

A small pilot on public human intracranial EEG from epilepsy patients. It asks whether a Kuramoto-type effective-coupling estimate
separates seizure-onset-zone (SOZ) contacts from other contacts of the same electrode group better than standard synchrony (wPLI),
and records what the data, the labels and the pipeline do and do not support. **Status: pilot, not peer reviewed.** Confirmatory and
exploratory results are labelled as such.

## Key findings

1. **Confirmatory (pre-declared) question: no evidence that the coupling estimate adds value.** In success-outcome patients (14 with
   coupling features) no band's coupling-minus-wPLI contrast passed Holm correction (smallest Holm p = 0.186, theta).
   Across 10 analyses (39 band contrasts) 4 contrasts passed Holm within their own analysis, with conflicting signs and no consistent
   band, so I do not interpret them (see Results).
2. **Exploratory: baseline power is higher in SOZ contacts than in non-SOZ contacts of the same electrode group** in 15 of 17
   success-outcome patients (mean within-group AUROC 0.68, 95% CI 0.56-0.79, BH q = 0.011). The direction holds under three reference
   schemes, two channel screens and each center subset that is large enough to say anything. It is **not** seen in the 8 failure-outcome
   patients (mean 0.48, 4 of 8 above 0.5; individual values range from 0.00 to 0.91). It may reflect electrode placement, gain or channel
   quality, or early pre-ictal change, so it is an association, not a mechanism or a clinical marker.
3. **Method result (simulation only):** the coupling estimator recovers known sparse Kuramoto coupling when given about 60 s of data
   (edge AUROC about 0.92 at 10 dB with common noise, N = 20) and degrades with dense coupling (0.69 at density 0.30), so a null on real
   data is not surprising.
4. **Data-quality findings** (see Data): four recordings are truncated in the public snapshots v1.0.1-v1.0.7; there are no interictal
   sessions; no electrode coordinates; the recording reference is undocumented.

## Data and provenance

OpenNeuro ds003029 (Epilepsy-iEEG-Multicenter-Dataset), CC0, DOI doi:10.18112/openneuro.ds003029.v1.0.7. Public centers: NIH (`pt`),
JHH (`jh`), UMMC (`ummc`), UMF (`umf`); 35 patients, 106 runs, all `task-ictal`, BrainVision float32. Contact-level SOZ labels come
from `sourcedata/clinical_data_summary.xlsx` (column `soz_contacts`; 34 of 35 patients labelled).

* **Truncated files.** In snapshots v1.0.1-v1.0.7 the `.eeg` files of `sub-umf002` to `sub-umf005` are 0.2-0.7 MB, do not divide into whole
  samples for their channel counts and are shorter than their own seizure markers. Snapshot v1.0.0 holds files whose sizes fit the
  headers and events. They were fetched from the dataset's public versioned S3 objects and accepted only after size and MD5 matched
  (`configs/umf_v1.0.0_replacements.tsv`). Everything else is v1.0.7, verified against `configs/manifest_ds003029_v1.0.7.tsv`.
* **Sampling rates** differ (about 250-2000 Hz); the `.vhdr` interval is truncated to whole microseconds, so the JSON rate is used.
* **No interictal data** in this version: the baseline is the pre-ictal window (not interictal).
* **Channel flags:** the dataset's `bad` flags agree with the clinical sheet's `bad_contacts`; at UMMC the signal-based screen removes
  63% of non-SOZ vs 7% of SOZ contacts (other centers: equal rates), so UMMC is also reported separately.
* **Seizure times:** UMF/UMMC markers are clean; NIH needed 10 hand decisions and JHH is free text (decisions in
  `configs/seizure_overrides.tsv`). The JHH `SZ EVENT` marker is used only as a conservative reference for the baseline window.

## Pipeline

Run from the repository root (each script has `--help`). All thresholds are command-line arguments and are saved in `params.json`.

```
python scripts/audit_dataset.py       --root <bids_meta> --out audit_out                      # metadata audit
python scripts/verify_manifest.py     --root <bids_full> --manifest configs/manifest_ds003029_v1.0.7.tsv --overrides configs/umf_v1.0.0_replacements.tsv --require-all
python scripts/build_soz_labels.py    --xlsx <clinical_data_summary.xlsx> --bids <bids_v1.0.7> --out labels_out
python scripts/draft_seizure_times.py --bids <bids_full> --out labels_out/seizure_times_draft.tsv
python scripts/finalize_seizure_times.py --draft labels_out/seizure_times_draft.tsv --overrides configs/seizure_overrides.tsv --out labels_out/seizure_times_curated.tsv
python scripts/extract_features.py    --root <bids_full> --labels labels_out/soz_labels.tsv --curated labels_out/seizure_times_curated.tsv --scheme raw --channel-filter signal_qc --out features/all_raw_qc
python scripts/evaluate_soz.py        --features features/all_raw_qc/features.tsv.gz --participants <bids_full>/participants.tsv --population S --out eval/primary_S
python scripts/make_figures.py        --eval eval --out figures
```
`scripts/kuramoto_validation.py` runs the simulation study (all data simulated and labelled as such). `python -m pytest -q tests` runs the
24 unit tests (fixtures are simulated test files, not data).

## Analysis in brief (full plan: `docs/analysis_plan.md`, fixed before any feature-versus-SOZ contrast; written 14 Dec 2026 before any feature-versus-SOZ contrast was computed; committed on `[fill in date]`, hash `[fill in]`; this is a self-reported timeline, not a registry pre-registration)

Baseline window = [2 s, reference time - 10 s], at most 60 s and at least 20 s. Features per channel: log band power and relative power
(theta, alpha, beta, gamma), line length, and within-group node strength of PLV, wPLI and Kuramoto-regression coupling (groups of at most
20 channels). Evaluation: within-group AUROC (SOZ vs non-SOZ), averaged per patient, feature direction chosen leave-one-patient-out,
contiguity-preserving shift null, patient as the unit of inference, bootstrap CIs over patients.

## Results

### Primary contrast (success-outcome patients): oscillator coupling minus wPLI

| band | patients | coupling (oriented AUROC) | wPLI (oriented AUROC) | delta (95% CI) | p (two-sided) | Holm p |
|---|---|---|---|---|---|---|
| theta | 14 | 0.586 | 0.361 | +0.225 (+0.099, +0.362) | 0.046 | 0.186 |
| alpha | 14 | 0.576 | 0.576 | +0.001 (-0.200, +0.201) | 0.993 | 1.0 |
| beta | 14 | 0.546 | 0.546 | +0.001 (-0.218, +0.223) | 0.989 | 1.0 |
| gamma | 14 | 0.533 | 0.529 | +0.004 (-0.162, +0.167) | 0.955 | 1.0 |

No band passes Holm correction. The theta difference is partly an artifact of the orientation rule: wPLI-theta sits below 0.5 because its
direction is inconsistent across patients, so the contrast is not evidence of a coupling advantage.

### All features, primary analysis (exploratory beyond the contrast above)

| feature | patients | raw mean AUROC | patients > 0.5 | oriented AUROC (95% CI) | BH q |
|---|---|---|---|---|---|
| logpow_total | 17 | 0.68 | 15/17 | 0.680 (0.560, 0.788) | 0.011 |
| logpow_theta | 17 | 0.644 | 14/17 | 0.644 (0.524, 0.751) | 0.027 |
| logpow_alpha | 17 | 0.603 | 11/17 | 0.603 (0.492, 0.709) | 0.128 |
| logpow_beta | 17 | 0.613 | 12/17 | 0.613 (0.497, 0.724) | 0.081 |
| logpow_gamma | 17 | 0.582 | 10/17 | 0.582 (0.447, 0.717) | 0.243 |
| line_length | 17 | 0.609 | 12/17 | 0.609 (0.492, 0.716) | 0.115 |
| relpow_theta | 17 | 0.524 | 9/17 | 0.406 (0.288, 0.522) | 0.966 |
| relpow_alpha | 17 | 0.431 | 6/17 | 0.569 (0.447, 0.681) | 0.243 |
| relpow_beta | 17 | 0.502 | 7/17 | 0.241 (0.168, 0.318) | 1.0 |
| relpow_gamma | 17 | 0.509 | 7/17 | 0.264 (0.173, 0.357) | 1.0 |
| plv_theta | 17 | 0.462 | 8/17 | 0.538 (0.409, 0.664) | 0.576 |
| plv_alpha | 17 | 0.456 | 9/17 | 0.544 (0.423, 0.675) | 0.575 |
| plv_beta | 17 | 0.447 | 6/17 | 0.553 (0.451, 0.657) | 0.522 |
| plv_gamma | 17 | 0.448 | 6/17 | 0.552 (0.454, 0.659) | 0.522 |
| wpli_theta | 17 | 0.511 | 9/17 | 0.386 (0.299, 0.474) | 1.0 |
| wpli_alpha | 17 | 0.46 | 9/17 | 0.540 (0.430, 0.657) | 0.522 |
| wpli_beta | 17 | 0.527 | 11/17 | 0.527 (0.402, 0.646) | 0.611 |
| wpli_gamma | 17 | 0.539 | 9/17 | 0.539 (0.427, 0.655) | 0.575 |
| coupling_theta | 14 | 0.414 | 4/14 | 0.586 (0.497, 0.682) | 0.243 |
| coupling_alpha | 14 | 0.576 | 7/14 | 0.576 (0.439, 0.699) | 0.479 |
| coupling_beta | 14 | 0.454 | 6/14 | 0.546 (0.418, 0.672) | 0.522 |
| coupling_gamma | 14 | 0.467 | 4/14 | 0.533 (0.408, 0.646) | 0.611 |

`raw mean AUROC` > 0.5 means higher in SOZ contacts. The oriented AUROC can fall far below 0.5 when patients split between positive and
negative effects (leave-one-patient-out orientation penalises heterogeneity), e.g. relative beta and gamma power.

![primary features](figures/fig1_features_primary.png)

### Total power across analyses

| analysis | patients | raw mean AUROC | patients > 0.5 | oriented AUROC | BH q |
|---|---|---|---|---|---|
| primary (success patients, raw reference, signal screen) | 17 | 0.68 | 15/17 | 0.68 | 0.011 |
| global common-average reference | 17 | 0.723 | 15/17 | 0.723 | 0.005 |
| group common-average reference | 17 | 0.669 | 12/17 | 0.669 | 0.022 |
| dataset bad flags instead of signal screen | 16 | 0.657 | 13/16 | 0.657 | 0.011 |
| without UMMC | 11 | 0.707 | 10/11 | 0.707 | 0.011 |
| UMMC only | 6 | 0.63 | 5/6 | 0.63 | 0.643 |
| NIH only | 8 | 0.641 | 7/8 | 0.641 | 0.539 |
| units with >= 3 per class (exploratory) | 12 | 0.73 | 11/12 | 0.73 | 0.004 |
| all labelled patients | 28 | 0.619 | 22/28 | 0.619 | 0.022 |
| failure-outcome patients | 8 | 0.478 | 4/8 | 0.21 | 1.0 |

![per-patient direction](figures/fig2_patients_total_power.png)

### Sensitivity of the coupling-minus-wPLI contrast

4 of 39 band contrasts passed Holm within their own analysis (global CAR alpha +0.247; group CAR gamma -0.330; UMMC-only beta +0.354;
all-labelled gamma -0.240). Signs conflict and no band recurs, so none is treated as a finding.

![sensitivity](figures/fig3_sensitivity.png)

## Limitations

* Small sample: 17 success-outcome patients (14 with coupling). A null cannot show the coupling estimate is useless, only that this
  pilot cannot show an advantage.
* SOZ labels are clinical hypotheses (early-onset vs spread is not defined in the sheet); no resection labels were used.
* The baseline is pre-ictal, not interictal, and may contain early ictal change; the 10 s guard only partly addresses this.
* Electrode groups come from contact names; grid geometry and coordinates are unknown, and the recording reference is undocumented.
* Per-patient AUROCs of exactly 0 or 1 occur for patients with tiny groups; an exploratory check with at least 3 contacts per class
  strengthens the power result (0.73, 11 of 12 patients) but leaves too few patients for coupling.
* Several analyses were run; all are reported, none was selected after the fact. One robustness analysis (`min-per-class 3`) was added
  after the first results and is labelled exploratory in the deviation log.
* The coupling estimator was validated on simulated data only; real iEEG is non-stationary, non-sinusoidal and broadband.

## Repository layout

* `scripts/` pipeline code (every script has `--help`); `tests/` unit tests on simulated fixtures
* `configs/` integrity manifest, UMF replacement table, seizure-time decision record, and `data.yaml` (documentation of the settings used)
* `docs/analysis_plan.md` the analysis plan and deviation log
* `results/labels/` SOZ labels, their QC report, draft and curated seizure times
* `results/eval/<analysis>/` evaluation outputs for the primary analysis and every sensitivity analysis
  (`S_no_line_no_gamma` was produced by an earlier version of `evaluate_soz.py` that did not write the raw-direction files; its statistics are unchanged)
* `results/simulation/` simulated-data validation of the coupling estimator (all data simulated)
* `figures/` the three figures used above (regenerated by `scripts/make_figures.py`)
* Not in the repository (regenerable, large or third-party): the ds003029 recordings, per-channel feature tables, run logs.

## Citation

* Dataset: Li et al., Epilepsy-iEEG-Multicenter-Dataset, OpenNeuro ds003029, doi:10.18112/openneuro.ds003029.v1.0.7 (CC0).
  Four UMF recordings were taken from snapshot 1.0.0 (see Data).
* Li et al., Neural fragility as an EEG marker of the seizure onset zone, Nature Neuroscience 2021, doi:10.1038/s41593-021-00901-w.
* Preprint requested by the dataset authors: doi:10.1101/862797.
