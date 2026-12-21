# Uncertainty in exoplanet target selection for transmission spectroscopy

Reproducibility materials for the manuscript **Uncertainty in Exoplanet Target Selection for Transmission Spectroscopy: Shortlist Stability and Measurement Precision**.

This is a catalogue-based sensitivity study of the Transmission Spectroscopy Metric (TSM), not a detection of new planets or an instrument-specific forecast. The manuscript is a research draft; this repository does not imply journal acceptance or peer review.

## What is included

- **data/NASA_raw_data.csv** — frozen 4,833-row NASA Exoplanet Archive query from 21 December 2026 UTC.
- **data/query.txt** — exact query used to select transiting confirmed planets.
- **data/retrieval_info.txt** — original recorded source, table, time and count.
- **run_analysis.py** — complete analysis and figure generation using the frozen data; no network connection needed.
- **Exoplanet_TSM_Research.ipynb** — the original numerical notebook stages adapted for the same offline input and repository-relative output paths (execution outputs cleared).
- **reference_results/** — 14 archived CSV outputs from the original analysis.
- **figures/** — the six manuscript figures in high-resolution PNG and vector PDF.
- **verify_results.py** — compares regenerated CSVs with the archived results.
- **requirements.txt** — pinned Python package versions from the successful reproduction.
- **SHA256SUMS.txt** — SHA-256 checksums of the frozen input and reference tables.
- **verification.txt** — record of the successful numerical reproduction.

## Reproduce the analysis

Use Python 3.12 (tested with Python 3.12.16). Open a terminal in the repository root.

    python -m venv .venv

Activate the environment:

- Windows PowerShell: .\.venv\Scripts\Activate.ps1
- Windows Command Prompt: .venv\Scripts\activate.bat
- macOS/Linux: source .venv/bin/activate

Then run:

    python -m pip install -r requirements.txt
    python run_analysis.py
    python verify_results.py

The full run uses 10,000 realisations for each relevant scenario, so it may take a few minutes and can use substantial memory. All newly generated outputs are written to reproduced/; the frozen data and archived reference tables are not modified. Verification fails if a table is missing or numerical differences exceed the specified tolerances. Minor rendering differences can occur across systems because of fonts and graphics backends.

The script is also suitable for running in an IDE. For interactive work, install Jupyter in the environment (python -m pip install jupyter) and open the included notebook from the repository root. Alternatively, extract the full repository in Colab and set the notebook's working directory to the extracted repository root so data/NASA_raw_data.csv exists. The offline notebook follows the same core calculation stages. The command-line script is the tested reproduction route.

## Main results

The complete-case sample contains 567 planets orbiting 415 distinct hosts. Baseline retention of the top 10, 20 and 50 lists is 61.873%, 70.4145% and 77.447%, respectively.

The first-order, per-planet normalised variance shares average 57.27% for mass and 31.19% for radius. Probability-based selection improves expected top-10 overlap by 4.828 percentage points in held-out simulated draws from the same model. Reducing the mass log-space uncertainty widths by 50% raises nominal top-10 retention by 12.496 percentage points; reducing radius widths by 50% raises it by 2.839 percentage points.

These findings are conditional on the sample, uncertainty model and ranking objective. The independent evaluation draws are not an external observational validation.

## Analysis outline

1. Audit the catalogue and filter for measured mass provenance, complete finite inputs, valid limits, nominal radii below 10 Earth radii and nonzero uncertainties.
2. Recalculate the standard TSM and compare against the archived calculation.
3. Propagate positive physical parameter errors using piecewise log-space perturbations; use additive perturbations for J magnitude. Host-shared stellar draws and fixed nominal scale factors define the baseline.
4. Rank each simulated population and estimate rank intervals, membership probability and nominal shortlist retention.
5. Compare sensitivity scenarios, first-order per-planet uncertainty contributions and matched-fraction class results.
6. Evaluate nominal, median, tenth-percentile and probability-based selection in separate simulated draws.
7. Run paired mass/radius uncertainty-width reductions at fixed central values.

Baseline seed: 42. Alternate-seed check: 123. Held-out model evaluation seed: 2027. Precision experiments use paired random draws with seed 42.

The source is a composite catalogue, not a collection of joint measurement posteriors. The error transformations are illustrative distribution models; one nonpositive reported mass lower bound uses a finite positive fallback. Some simulated radii exceed the nominal calibration range. The simulations do not account for all parameter covariances or guarantee actual atmospheric detectability. The precision experiments compare model width changes, not equal observational cost.

## Data and results dictionary

The raw catalogue columns and units are documented in the NASA Exoplanet Archive PSCompPars column definitions:
https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html

| Output | Description / manuscript use |
|---|---|
| data_quality.csv | Input completeness |
| sample_selection.csv | Sequential filters (Table 1) |
| analysis_sample.csv | Eligible 567 planets, before derived metrics |
| tsm_nominal_results.csv | Calculated metric and nominal size class (Fig. 1) |
| uncertainty_diagnostics.csv | Fractional parameter uncertainty summaries |
| monte_carlo_results.csv | Planetwise rank and TSM quantiles, top-K membership probabilities (Figs. 2–3) |
| robustness_results.csv | Baseline retention and sensitivity checks (Tables 2 and 4) |
| uncertainty_budget.csv | Normalised variance terms and dominant parameter (Table 3) |
| uncertainty_by_size_class.csv | Mean normalised variance shares by radius class (Fig. 4) |
| class_stability.csv | Fixed-K class comparisons |
| fraction_matched_stability.csv | Matched-fraction chance-adjusted retention (Fig. 5) |
| selection_comparison.csv | Held-out model evaluation of four selection rules (Table 5) |
| selection_catalog.csv | Selected targets for each rule and shortlist size |
| measurement_precision_results.csv | Controlled log-space width reductions and paired bounds (Tables 6–7, Fig. 6) |

The script additionally generates measurement_priority_comparison.csv, data completeness and supplementary sensitivity figures in reproduced/. This extra comparison is derived from the precision results; the verifier checks the 14 archived CSVs, not this new convenience output.

## Manuscript figures

- Fig_01_validation — nominal TSM agreement
- Fig_02_rank_stability — median ranks and central 90% rank intervals
- Fig_03_shortlist_reliability — estimated top-20 membership probabilities
- Fig_04_uncertainty_budget — class-specific first-order variance shares
- Fig_05_fraction_stability — chance-adjusted class retention
- Fig_06_precision_sensitivity — mass/radius uncertainty-width experiments

The figure files in figures/ are the prepared high-resolution versions. Recreated plots are written separately to reproduced/.

## Data source and references

The numerical input consists of public astronomical catalogue records. The snapshot uses the Planetary Systems Composite Parameters (PSCompPars) table. For attribution and current source information, see the [NASA Exoplanet Archive acknowledgment guidance](https://exoplanetarchive.ipac.caltech.edu/docs/acknowledge.html). The archive is operated by the California Institute of Technology under contract to NASA through the Exoplanet Exploration Program. The snapshot's original acquisition details are in data/retrieval_info.txt.

- NASA Exoplanet Archive, Planetary Systems Composite Parameters Table: https://doi.org/10.26133/NEA13
- Christiansen et al. (2025), The NASA Exoplanet Archive and Exoplanet Follow-up Observing Program: Data, Tools, and Usage. https://doi.org/10.3847/PSJ/ade3c2
- Kempton et al. (2018), A Framework for Prioritizing the TESS Planetary Candidates Most Amenable to Atmospheric Characterization. https://doi.org/10.1088/1538-3873/aadf6f
- NASA Exoplanet Archive, composite table explanations: https://exoplanetarchive.ipac.caltech.edu/docs/pscp_about.html
- NASA Exoplanet Archive, calculated parameters: https://exoplanetarchive.ipac.caltech.edu/docs/pscp_calc.html

## Assistance and reuse

Generative AI (ChatGPT) assisted with the analysis code, output checks, literature and reference work, documentation, and manuscript drafting and revision. Users should cite the underlying data archive and the original TSM paper when using these materials.

No code license has been selected on the author's behalf, and no license is asserted over third-party catalogue data. Review upstream terms and choose an appropriate code license before releasing the repository for reuse. This package omits the private manuscript and personal contact information.
