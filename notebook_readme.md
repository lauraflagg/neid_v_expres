# Notebook readme

Notes for anyone, human or agent, writing a new notebook in this directory that reads the outputs of an existing one.
Each section covers one notebook: what it does, what it reads, and what it writes, with the output format in enough detail to load the files without opening the notebook.

---

## `read_coadds_multidates-werr-h-alpha.ipynb`

### Summary

The notebook measures the equivalent widths (EWs) of activity-sensitive and comparison lines in daily NEID and EXPRES solar coadds. The two spectrographs observed the Sun over the same time windows, and the notebook compares their EWs date by date.

Main steps:

1. Read the coadds and find the dates with data from both spectrographs.
2. Define `fit_linear_continuum`, a linear upper-envelope continuum fit:
   - Pixels in the continuum windows are split into `nbins` bins, and the 90th-percentile flux of each bin is taken.
   - A weighted line is fitted to those points, with asymmetric sigma clipping.
   - At very high S/N, if clipping on the formal errors would leave fewer than `min_bins` bins, it clips on the robust scatter of the residuals instead (`clip_fallback`).
3. Define `equivalent_width`:
   - EW = Σ (1 − F/F_cont) Δλ over center ± halfwidth.
   - Bad pixels inside the line window are filled by linear interpolation.
   - Errors: an analytic error (flux noise plus continuum covariance), and a Monte Carlo error from a parametric bootstrap around a Savitzky–Golay-smoothed copy of the spectrum.
4. A test cell on fake spectra: Gaussian, Voigt, Lorentzian, triangular and flat-bottomed lines; S/N 10–5000; sloped continua; blends; NaN gaps. It checks the bias and the error calibration. Its final `assert` raises an error if any case is outside the tolerances; if it does, "Run All" stops there, and the later cells must be run by hand.
5. EW loops for each line (table below), then NEID vs EXPRES plots, and correlations between lines within each spectrograph.
6. A telluric test: Fe I lines in the Na D order, chosen from a PSG telluric model as telluric, weak-telluric or clean. Their EWs are correlated with Na D2 and H-alpha to test whether the H-alpha and Na D changes are telluric.
7. Export of all results: `ew_results_2024.csv` and `ew_results_2024.pkl`.

Lines measured, with the settings at the time of writing. Wavelengths are vacuum Å; "order" is the index after dropping the first `NEID_starting_idx` NEID orders, so it is the same index for both spectrographs. Settings may have changed since; the `'settings'` entry in `ew_results_2024.pkl` records the values actually used for a given output.

| Line | Order | Center | Integration ± (Å) | Continuum windows (Å) |
|---|---|---|---|---|
| H-alpha | 67 | 6564.614 | 8.0 | 6538–6547, 6584–6600 |
| Na D2, D1 | 56 | 5891.583, 5897.558 | 2.5 | 5876–5888, 5902–5914 (shared) |
| Mg b4, b2, b1 | 42 | 5168.761, 5174.125, 5185.048 | 1.0 | 5152–5163, 5196–5224 (shared) |
| H-beta | 34 | 4862.683 | 8.0 | 4826–4834, 4881–4889 |
| H-gamma | 19 | 4341.692 | 8.0 | 4316–4323, 4361–4368 |
| K I 7699 | 81 | 7701.083 | 0.8 | 7696.6–7697.8, 7702.3–7711.5 |
| Fe I telluric-test lines (8) | 56 | see below | 0.3 | center ± (0.3 to 2.0), `nbins=10` |

Telluric-test Fe I lines (name = air wavelength; value = vacuum center used). The "model telluric EW" is the PSG H2O absorption within ±0.3 Å of the line, in mÅ.

| Name | Vacuum center | Group | Model telluric EW (mÅ) |
|---|---|---|---|
| Fe I 5883.82 | 5885.448 | telluric | 3.69 |
| Fe I 5914.20 | 5915.812 | telluric | 2.14 |
| Fe I 5909.97 | 5911.604 | telluric | 1.77 |
| Fe I 5905.67 | 5907.300 | weak telluric | 0.87 |
| Fe I 5859.59 | 5861.199 | weak telluric | 0.79 |
| Fe I 5862.36 | 5863.984 | clean | 0.07 |
| Fe I 5856.09 | 5857.702 | clean | 0.03 |
| Fe I 5852.22 | 5853.842 | clean | 0.02 |

### Input files

- **`coadds_outputs_2024.h5`**: daily solar coadds (HDF5).
  - `data['NEID' | 'EXPRES'][<field>][<date_key>]`, with `<field>` one of `'wls'` (wavelength, Å), `'coadds'` (flux) and `'uncs'` (flux uncertainty). There is also a `'date_sets'` group, which this notebook doesn't use.
  - Date keys are zero-padded strings: `'0000'`, `'0001'`, …
  - Each entry is a 2-D array (orders × pixels):
    - NEID has more orders than EXPRES; the notebook drops the first `NEID_starting_idx` NEID orders (9 at the time of writing), so that order indices match.
    - The two spectrographs have different numbers of pixels per order.
  - Some entries may be empty, with shape `(0,)`; the code skips those dates.
  - `data['overlaps']`: an array of shape (number of date keys, 2) with the start and end JD of each date's NEID–EXPRES overlap, in the same order as the date keys.
  - Wavelengths are **vacuum** and in the **solar rest frame**.
  - Flux is not normalized: it has different scales in the two instruments, and the continuum level varies with date.
  - Some pixels are NaN, both at order edges and in gaps.
- **`wavelength_centers.csv`**: central wavelength of each order. Read by an earlier cell, not by the EW analysis.
- **`svalue.py`**: imported by an older Ca H & K S-value cell, which is now commented out.
- The PSG telluric transmission model (`psg_trn_opt.txt`, vacuum μm, 0.4–1.1 μm, R ≈ 25,000) was used outside the notebook to choose the telluric-test lines and windows. The notebook doesn't read it.

### Output files

Both are written by the export cell near the end of the notebook, into this directory. They are overwritten on each run. All EWs are in **Å**, positive for absorption.

#### `ew_results_2024.csv`

One row per date measured. Dates with empty coadds are left out, so `date_key` may skip values. Dates flagged as bad are kept; use the `good_*` columns to drop them. Which dates are bad depends on the run.

| Column(s) | Meaning |
|---|---|
| `date_key` | Date key in `coadds_outputs_2024.h5` (`'0000'`…) |
| `overlap_mid` | Midpoint of the NEID–EXPRES overlap, ISO time (UTC) |
| `<line>_<spec>_ew` | EW (Å) |
| `<line>_<spec>_ew_unc` | Monte Carlo 1σ uncertainty (Å). **Use this one.** |
| `<line>_<spec>_ew_unc_analytic` | Analytic 1σ uncertainty (Å). Its continuum part is 20–40% too small; it is inflated by the continuum fit's reduced χ² when that exceeds 1, which at very high S/N can make it far too large. |
| `<order>_<spec>_cont_level` | Continuum intercept of the fit for that order (flux units). Used to flag bad coadds. |
| `good_ew` | True if the date is good in the H-alpha, Na D and Mg b orders for both spectrographs (continuum > 0.5 × median). Used for most plots. |
| `good_Hbeta`, `good_Hgamma`, `good_KI` | `good_ew` combined with the same check in the H-beta, H-gamma or K I order |

- `<spec>` is `NEID` or `EXPRES`.
- `<line>` is one of (if the notebook hasn't changed since this was written): `Halpha`, `Hbeta`, `Hgamma`, `KI_7699`, `NaD_D2`, `NaD_D1`, `Mg_b4`, `Mg_b2`, `Mg_b1`, `FeI_5883.82`, `FeI_5914.20`, `FeI_5909.97`, `FeI_5862.36`, `FeI_5852.22`, `FeI_5856.09`, `FeI_5859.59`, `FeI_5905.67`.
- `<order>` is one of `Halpha`, `NaD`, `Mg`, `Hbeta`, `Hgamma`, `KI_7699`.

Example:

```python
from astropy.table import Table
t = Table.read('ew_results_2024.csv', format='ascii.csv')
good = t['good_ew'] == 'True'   # astropy may read the bool column as strings; check t['good_ew'].dtype
x, y = t['Halpha_NEID_ew'][good], t['Halpha_EXPRES_ew'][good]
```

#### `ew_results_2024.pkl`

A pickled dictionary:

- `'table'`: dict of numpy arrays, one per CSV column, with the same names.
- `'settings'`:
  - `'NEID_starting_idx'`, `'ew_units'` (`'Angstrom'`) and `'n_mc'`.
  - `'Halpha'`, `'Hbeta'`, `'Hgamma'`, `'KI_7699'`: dicts of `order`, `center`, `halfwidth` and `cont_windows`.
  - `'NaD'`, `'Mg'`: the same, with `centers` (a dict of line → vacuum center) instead of `center`.
  - `'telluric_test'`: `order`, `centers`, `weak_centers`, `telluric` (line → True/False), `halfwidth`, `cont_width`, `nbins` and `model_telluric_ew_mA`.
- `'correlations'`: `{'telluric_test': {...}, 'weak_telluric': {...}}`.
  - Keys are `(spectrograph, reference line, test line)`, for example `('NEID', 'Na D2', 'Fe I 5883.82')`. The H-alpha reference is written `r'H$\alpha$'`.
  - Values are Pearson r over the `good_ew` dates.

### Caveats for anyone using the outputs

- **Tellurics.** When this was written, NEID and EXPRES EWs were well correlated for Na D and H-alpha. Within each spectrograph, Na D and H-alpha correlate with each other and with Fe I lines that overlap telluric water lines in the PSG model, but not with clean Fe I lines. The common changes are probably mostly telluric water vapour, not solar activity. The PSG model also has about 23 mÅ of water absorption inside the H-alpha integration window.
- **Wings in the continuum windows.** H-alpha, H-beta and H-gamma wings extend past their integration windows. The continuum windows can't be placed fully outside the wings within one EXPRES order, so these EWs are somewhat low and partly depend on continuum placement.
- **Low S/N.** In the fake-spectrum test, EWs at very low S/N (about 10) are biased by a fraction of their uncertainty.
- **Results depend on the method.** The continuum method and error method were changed on 2026-12-11: smoothed bootstrap for the Monte Carlo errors, the clipping fallback, wider H-alpha windows and `nbins=10` for the Fe I lines. Outputs written before that date are not comparable.
