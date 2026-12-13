# Hand-laterality EEG: central alpha and temporal alignment

Research software and aggregate results for two retrospective analyses of the historical hand-laterality experiment. The central-alpha analysis addresses the relation of lateralized power to depicted and chosen sides. The separate temporal-alignment analysis studies reaction-time information in response- and stimulus-aligned EEG. Both use the same historical cohort; they are not independent replications.

## Contents and scope
- `code/`: original CSD extraction and focused statistical analysis, voltage extraction and original decoding, expanded decoding and auxiliary controls, nonlinear latency sensitivity, crossed duration prediction, sampled-template analysis, synthetic illustration and figure generation.
- `aggregate_results/`: cohort-level estimates for the primary alpha analysis, voltage decoding and controls, duration comparisons and simulation. No participant-level results, raw signals, private manifests or trial logs are included.
- The original central-alpha manuscript also reports previously completed exact-image, geometry, trial-history, trigger and slow-wave analyses. This package preserves the primary spectral code and the new additions; those earlier ancillary analyses' original scripts are not all included and require the earlier research-support archive. It is not a full reconstruction of that archive.

## Reproduce the public illustration and figures
Install dependencies from `requirements.txt`. Run from the repository root:

```sh
python code/simulate_alignment.py --out aggregate_results
python code/plot_duration.py aggregate_results figures
```

These operations need no restricted data. The synthetic example is intentionally illustrative, not a fitted physiological model.

## Reproduce empirical analyses with authorized private inputs
Keep all individual data, including derived features and outputs, outside the repository. The voltage stage expects the 21 `*_voltage.npz` files, `aligned_trials.csv` (original unmodified file), `design.json` and `manifest.json` from the private ERP extraction. The loader verifies source-table, per-record trial serialization and NPZ hashes. Use the recorded extraction environment in `aggregate_results/versions.json` if serialization differs. The manifest is private and must not be added to GitHub.

PowerShell example (replace private directory names with actual paths):

```powershell
$env:ALICE_DATA_ROOT = 'C:\private\alice_voltage'
$env:ALICE_OUTPUT_ROOT = 'C:\private\alice_followup_results'
python code/secondary.py
python code/auxiliary_control.py
python code/duration_calibrated.py
python code/duration_template.py
python code/build_duration_aggregates.py $env:ALICE_OUTPUT_ROOT
```

For nonlinear reaction-time sensitivity, use the private response-CSD directory containing the per-record `*_csd.csv.gz` and `*_trials.csv` files:

```powershell
python code/alpha_rt_control.py 'C:\private\response_csd_v1' $env:ALICE_OUTPUT_ROOT
```

Raw recovery and extraction scripts are supplied for users with permission to use the original recording archives and directory structure. `erp_cohort.py --root PRIVATE_ROOT --out PRIVATE_OUTPUT` requires the validated aligned-trial and recording-QC files, and the original raw ZIPs; `csd_response.py PRIVATE_ROOT PRIVATE_CSD_OUTPUT` and `csd_statistics.py PRIVATE_CSD_OUTPUT` reconstruct the focused spectral analysis. See script docstrings and command-line help. The raw recordings were not reprocessed independently for this release; the new analyses use verified derived features. All newly produced participant files remain private.

## Interpretation
- Original central-alpha contrast: 3.83 dB in 16 participants, 3,505 trials. The voltage analysis is complementary and exploratory. Auxiliary channels also predict chosen laterality on error trials; independent neural choice formation is not identified.
- The duration comparison estimates within-participant/geometry-cell centered log latency, not a prospective RT forecast. Response alignment uses the known response marker, and test-cell centering uses observed latency distributions. Supervised coefficients and calibration exclude the test participant and geometry group; unsupervised preprocessing and independent donor templates can use data from the test participant.
- Template and residual features are constructed conditional on observed RT. The template alone cannot be treated as prediction of an unknown RT. Subtraction can remove genuine decision-related components. The overlapping training sets and retrospective model selection limit inferential interpretation. Sign-flip probabilities from the original CSD code are sampled for larger cohorts, whereas the focused contrast and new exploratory analyses use exhaustive sign flips where specified.

## Release and access
Proposed first release: v1.0.0. Authors must confirm authorship, license, authorization for public release of aggregate results and code, and the repository name before creating a release or registering a DOI. No private participant data or manuscripts are bundled. No DOI has been assigned here.

## Public-release boundary
The initial source tree is deliberately restricted to the listed scripts, documentation, and aggregate tables. Keep any data acquired under the original consent outside the public repository. Do not use `git add -f` on individual-level data. The author team should supply its agreed software license before publishing the archival release.
