# Notebook readme

Notes for anyone, human or agent, writing a new notebook in this directory that reads the outputs of an existing one.
Each section covers one notebook: what it does, what it reads, and what it writes, with the output format in enough detail to load the files without opening the notebook.

---

## `read_coadds_multidates-werr-h-alpha.ipynb`

### Summary

The notebook measures the equivalent widths (EWs) of activity-sensitive and comparison lines in daily NEID and EXPRES solar coadds. The two spectrographs observed the Sun over the same time windows, and the notebook compares their EWs date by date.

Main steps:

1. Read the coadds and find the dates with data from both spectrographs, with the functions in `coadds.py`. The loops read each date's spectra with `coadds.has_data` and `coadds.get_order` (or `get_spectra` for all orders).
2. Import `fit_linear_continuum` from `continuum.py`, a linear upper-envelope continuum fit:
   - Pixels in the continuum windows are split into `nbins` bins, and the 90th-percentile flux of each bin is taken.
   - A weighted line is fitted to those points, with asymmetric sigma clipping.
   - At very high S/N, if clipping on the formal errors would leave fewer than `min_bins` bins, it clips on the robust scatter of the residuals instead (`clip_fallback`).
3. Import `equivalent_width` from `line_fitting.py` (with the older, simpler `measure_equivalent_width`, which the analysis doesn't use):
   - EW = Σ (1 − F/F_cont) Δλ over center ± halfwidth.
   - Bad pixels inside the line window are filled by linear interpolation.
   - Errors: an analytic error (flux noise plus continuum covariance), and a Monte Carlo error from a parametric bootstrap around a Savitzky–Golay-smoothed copy of the spectrum.
4. A test cell on fake spectra: Gaussian, Voigt, Lorentzian, triangular and flat-bottomed lines; S/N 10–5000; sloped continua; blends; NaN gaps. It reports the bias and the error calibration of every case, but the pass/fail checks cover less:
   - Bias is checked only at S/N ≥ `bias_min_snr` (50). Low-S/N bias is shown in the table but not checked.
   - Only the Monte Carlo error is checked, since it is the one the notebook uses. The analytic error's ratio is shown but not checked.
   - One case, a Lorentzian whose wings extend past the continuum windows, is expected to fail and is excluded.

   The final `assert` raises an error if any checked case is outside the tolerances; if it does, "Run All" stops there, and the later cells must be run by hand.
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
- **`coadds.py`, `continuum.py`, `line_fitting.py`, `line_masking.py`** (this directory): imported for the data loading, the continuum fit and the EW function (`line_fitting.py` imports `line_masking.py`).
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

---

## `read_coadds_multidates-werr-gaussfit.ipynb`

### Summary

A copy of `read_coadds_multidates-werr-h-alpha.ipynb` (above) that fits a Gaussian to each line instead of measuring its equivalent width. It compares the three fitted parameters (amplitude, center, sigma) between NEID and EXPRES and between lines, the same way the EW notebook compares EWs. It uses the same input file, line list, orders and continuum windows, and it doesn't need the EW notebook or its outputs.

Two things differ from the EW notebook:
- **Fit windows.** For the strong lines (H-alpha, H-beta, H-gamma, Na D, Mg b), the Gaussian is fitted only over the core, a window much narrower than the EW integration window. Over the full EW window these lines are far from Gaussian, and other lines fill much of it. The narrow Fe I and K I lines use the same windows as in the EW notebook.
- **Masking.** Other absorption lines, solar or telluric, inside each fit window are masked, so they don't pull the fit. (The EWs deliberately include them.)
- **Baseline (H-beta and H-gamma only).** The Gaussian hangs from a fitted baseline level instead of the continuum, because the broad wings hold the flux at the edges of the core window well below the continuum.

Main steps:

1. Read the coadds and find the dates with data from both spectrographs, with the functions in `coadds.py`, as in the EW notebook.
2. Import `fit_linear_continuum` and `default_cont_windows` from `continuum.py` (the same continuum fit as the EW notebook), and the masking functions from `line_masking.py` (step 4).
3. Import `fit_gaussian_line` (with `gauss_absorption`, `_fit_gauss_normalized` and `gauss_params`) from `line_fitting.py`:
   - Divides the flux by the linear continuum.
   - Fits `1 − amp · exp(−(λ − cen)² / (2 sig²))` with `scipy.optimize.curve_fit` to the good pixels within center ± halfwidth, weighted by the normalized errors. NaN and bad pixels are left out; they are not interpolated.
   - Pixels inside `mask_ranges` (other lines) are also left out of the Gaussian fit. They still count in the continuum fit.
   - With `fit_baseline=True`, it fits `base − amp · exp(…)` with `base` free, so `amp` is the depth below the baseline. Otherwise `base` is fixed at 1 and returned with NaN errors.
   - Errors:
     - **Covariance:** from the fit covariance, inflated by √(reduced χ²) when that exceeds 1. These leave out the continuum uncertainty.
     - **Monte Carlo:** the same smoothed-bootstrap method as the EW notebook, refitting both the continuum and the Gaussian on each draw. These include the continuum uncertainty.
   - A failed fit returns NaN values and `success = False`.
4. Masks for other lines (functions in `line_masking.py`):
   - `build_line_template` makes a median template: each date is continuum-normalized as in the fit, interpolated onto the first date's wavelength grid (grids differ slightly between dates), and the median is taken.
   - `find_blend_mask` finds other lines on the template. An "other line" is a local minimum whose prominence is at least `max(min_depth, k · noise)`, with `min_depth = 0.01` and `k = 5`; the noise comes from pixel-to-pixel second differences. Each one is masked over its minimum ± 1.25 × FWHM, with the FWHM measured at half prominence.
   - The target line is the local minimum nearest the nominal center, in units of its own FWHM. Its core, within 1 × FWHM/2.355 of that minimum, is never masked; `protect_halfwidth` overrides this with a fixed width.
5. A test cell on fake spectra with Gaussian lines of known parameters:
   - Narrow and broad lines, deep and shallow; sloped continua; blends in the continuum windows; NaN gaps; a true center offset from the nominal center; other lines inside the fit window.
   - A narrow core on broad wings, fitted over the core with a baseline, like H-beta and H-gamma. A Gaussian on a baseline only approximates that shape, so for this case the reference values come from the same fit to the noiseless spectrum. The test then checks the effects of noise, the continuum and the masks, not the model's accuracy.
   - For each case and S/N, the mask is found on the median of `n_template` noisy spectra, as for the real data.
   - Checked: the bias, the Monte Carlo errors, and that every in-window line is masked. The bias without the mask is shown for comparison.
   - Checks apply only at S/N ≥ `min_snr_checked` (50). Below that, the fits are dominated by noise and are nonlinear, so the results are shown in the table but not checked.
   - The final `assert` stops "Run All" there if any checked case fails.
6. `measure_gaussian_lines`, a helper that fits every line in one order for all dates and both spectrographs. Each line group calls it from its own cell: H-alpha, Na D, Mg b, H-beta, H-gamma, the telluric-test Fe I lines and K I.
   - It first reads all dates and builds NEID and EXPRES templates for each line. It finds masks on each and masks the union of the two on every date in both spectrographs, so the set of fitted pixels doesn't change from date to date.
   - It plots the templates with the fit window and masks shaded, prints the masked width, and shades the masks in the plot for one date.
   - `fit_baseline=True` (used for H-beta and H-gamma) passes the baseline option to `fit_gaussian_line` and also stores `base`.
7. Good-date masks from the continuum levels, as in the EW notebook. Plots also drop dates on which either spectrograph's fit failed.
8. For each parameter:
   - NEID vs EXPRES plots.
   - Line-pair correlations within each spectrograph: hydrogen pairs, Na D2 vs D1, and H-alpha vs Na D.
   - The telluric test: each Fe I line's parameter vs Na D2 and H-alpha, correlation vs model telluric EW, and NEID vs EXPRES.
   - K I vs NEID/EXPRES, Na D2 and H-alpha.
   - Centers are plotted as velocity offsets from the nominal line center, in m/s.
9. Export: `gauss_results_2024.csv` and `gauss_results_2024.pkl`.

The telluric-test lines are measured in a single loop, with no separate weak-telluric cells. The groups are in `tt_group` and the model telluric EWs in `model_tell_ew_mA`; the values are the same as in the EW notebook's table above.

### Input files

The same as the EW notebook: `coadds_outputs_2024.h5` (see the EW notebook's section for its format) and `wavelength_centers.csv`. The imports also need `coadds.py`, `continuum.py`, `line_fitting.py` and `line_masking.py` (all in this directory), `svalue.py`, and `notebook_export` for `export_notebook_to_pdf` in the last cell.

### Output files

Both are written by the export cell near the end, into this directory, and overwritten on each run.

Units:
- `amp`: line depth as a fraction of the continuum, dimensionless. For lines fitted with a baseline it's the depth below `base`, not below the continuum.
- `base`: fitted baseline level as a fraction of the continuum. Only for lines fitted with a baseline (H-beta and H-gamma).
- `cen`: Å, vacuum, solar rest frame. This is the fitted wavelength itself; plots show it as a velocity offset, but the files store it in Å.
- `sig`: Gaussian sigma in Å.

#### `gauss_results_2024.csv`

One row per date measured. Dates with empty coadds are left out, so `date_key` may skip values. Dates flagged as bad are kept; use the `good*` and `*_success` columns to drop them.

| Column(s) | Meaning |
|---|---|
| `date_key`, `overlap_mid` | As in `ew_results_2024.csv` |
| `<line>_<spec>_<p>` | Best-fit parameter, with `<p>` one of `amp`, `cen`, `sig`, plus `base` for lines fitted with a baseline (`Hbeta`, `Hgamma`) |
| `<line>_<spec>_<p>_unc` | Monte Carlo 1σ uncertainty. Includes the continuum; reflects noise only, not model mismatch. |
| `<line>_<spec>_<p>_unc_cov` | Covariance 1σ uncertainty, inflated by √(reduced χ²). For non-Gaussian lines this is dominated by model mismatch and can be far larger than the noise. |
| `<line>_<spec>_redchi` | Reduced χ² of the Gaussian fit. Very large for lines that aren't Gaussian at high S/N, which is expected. |
| `<line>_<spec>_success` | False if the fit failed; the parameters are then NaN |
| `<order>_<spec>_cont_level` | Continuum intercept in that order (flux units), used for the bad-date masks |
| `good` | Good in the H-alpha, Na D and Mg b orders for both spectrographs (continuum > 0.5 × median). Same definition as `good_ew` in the EW notebook. |
| `good_Hbeta`, `good_Hgamma`, `good_KI` | `good` combined with the same check in that order |

- `<spec>` is `NEID` or `EXPRES`.
- `<line>` is one of (if the notebook hasn't changed since this was written): `Halpha`, `NaD_D2`, `NaD_D1`, `Mg_b4`, `Mg_b2`, `Mg_b1`, `Hbeta`, `Hgamma`, `KI_7699`, `FeI_5883.82`, `FeI_5914.20`, `FeI_5909.97`, `FeI_5905.67`, `FeI_5859.59`, `FeI_5862.36`, `FeI_5856.09`, `FeI_5852.22`.
- `<order>` is one of `Halpha`, `NaD`, `Mg`, `Hbeta`, `Hgamma`, `KI_7699`.
- As with the EW CSV, astropy may read the boolean columns as strings; check the dtype.

#### `gauss_results_2024.pkl`

A pickled dictionary:

- `'table'`: dict of numpy arrays, one per CSV column.
- `'settings'`:
  - `'NEID_starting_idx'`, `'n_mc'`.
  - `'units'` and `'model'`: text descriptions of the parameters and the fitted model.
  - `'Halpha'`, `'NaD'`, `'Mg'`, `'Hbeta'`, `'Hgamma'`, `'telluric_test'`, `'KI_7699'`: each a dict with:
    - `order`, `centers` (line → vacuum center), `halfwidth` (the fit window is center ± halfwidth), `cont_windows` (None when per-line windows from `cont_width` are used), `cont_width` and `nbins`.
    - `mask_ranges`: line → list of masked `(wmin, wmax)` ranges in Å (vacuum, rest frame); empty if none.
    - `mask_blends` (whether masking was on) and `mask_kwargs` (settings passed to `find_blend_mask`; empty means the defaults).
    - `fit_baseline`: whether `base` was fitted.
  - `'telluric_test_groups'`, `'model_telluric_ew_mA'`.
- `'correlations'`: Pearson r over the plotted dates (good dates where both fits succeeded).
  - `'neid_vs_expres'`: keys `(line label, param)`.
  - `'line_pairs'`: keys `(spec, label x, label y, param)`.
  - `'telluric_test'`: keys `(spec, reference label, Fe I line, param)`; the references are `'Na D2'` and `r'H$\alpha$'`.
  - `'telluric_test_neid_vs_expres'`: keys `(Fe I line, param)`.
  - `'KI_7699'`: keys `('NEID vs EXPRES', param)` or `(spec, reference label, param)`.
  - Line labels use matplotlib math text, such as `r'H$\alpha$'`.

### Caveats for anyone using the outputs

- **Model mismatch.** H-alpha, H-beta, H-gamma, Na D and Mg b aren't Gaussian: they have broad or damping wings. Their parameters describe the core within the (narrow) fit window. At the window edges the flux is still held down by the wings. For H-beta and H-gamma, where this is strongest, a fitted baseline takes up that level, and `amp` is the depth below it. For H-alpha, Na D and Mg b the model still returns to the continuum, so the fit is a compromise near the window edges. The two kinds of `amp` aren't directly comparable. The parameters are useful for tracking changes from date to date, not as physical widths or depths, and changing the fit window changes them.
- **Masks.** Masks are found from the median of the dates in the run, so they can change if the set of dates changes. They are the same on every date and in both spectrographs.
  - Lines that overlap the target's core aren't masked: Fe I in Mg b4, for example, and telluric lines on top of a test line. Lines that make only a shoulder on the wing, with no local minimum of their own, aren't masked either.
  - A line within about 3 target sigmas of the center overlaps the core, so masking removes only part of its effect. The test cell's in-window lines are placed at least 4 sigmas out for this reason.
  - Telluric lines next to the telluric-test Fe I lines are masked when they show up as separate minima in the template, which reduces the contamination the test looks for.
- **Centers.** Centers include each instrument's wavelength zero point and convective blueshift, so NEID and EXPRES centers are offset. Compare changes, not absolute values.
- **Tellurics.** The caveats in the EW notebook's section also apply here: tellurics affect the Na D and H-alpha regions.
- **Uncertainties.** For the narrow Fe I and K I lines, which are close to Gaussian, both kinds of error are meaningful. For the strong non-Gaussian lines, use the Monte Carlo errors as the noise error; the covariance errors there mostly measure model mismatch.

---

## `read_coadds_multidates-werr-streamlines-modules.ipynb`

The version of the streamlines notebook that uses the modules. It replaces `old_read_coadds_multidates-werr-streamlines.ipynb`, which has the same code inline and writes the same results to `line_fit_results_neid_expres_overlap_2024_fitrange_p15.pkl`.

### Summary

The notebook fits a Gaussian to every line of an RV line list in the NEID and EXPRES coadds on each date with data from both, in every order where the line lies away from the order edges.

Main steps:

1. Read the coadds and find the dates with data from both spectrographs, with `coadds.open_coadds` and `coadds.find_overlap_dates`. Each date's spectra are read with `coadds.get_spectra`, keeping **all** NEID orders (`neid_starting_idx=0`), unlike the EW and Gaussian-fit notebooks.
2. Read the line list and `wavelength_centers.csv`.
3. For each date (`get_fit_results`, defined in the notebook):
   - `bulk_line_fitting.select_lines` keeps the lines inside the wavelength range common to both spectrographs that are more than `dist_from_edge` pixels from the edges of at least one order in each spectrograph.
   - `bulk_line_fitting.fit_lines` fits each of those lines in each order where it is more than `dist_from_edge` pixels from the edges, separately for NEID and EXPRES. The fit uses lmfit, in velocity relative to the line-list wavelength, over ±`fit_range` Å, with NaN-flux pixels excluded and weights 1/err².
   - The model (`gaussian_w_slope`) is a Gaussian with area `amp` (bounded ≤ 0) plus a linear baseline `bas + slope·v`. The center `cen` is bounded to ±2 km/s.
   - The fit is done twice. The first fit is on the raw flux. Then the flux is divided by that fit's baseline and slope, and the second fit is on the detrended flux, starting from the first fit's width.
4. Save the results to `line_fit_results_neid_expres_overlap_2024_fitrange_p15_v2.pkl`.

Settings at the time of writing: `fit_range=0.15` Å, `dist_from_edge=800` pixels, lines restricted to the common range of the two spectrographs. Settings aren't saved in the output.

### Input files

- **`coadds_outputs_2024.h5`**: daily solar coadds; see the EW notebook's section for the format.
- **The RV line list**, `../../RvLineList_allowBlends=0_..._VACUUM.csv` (two directories up; the full name is in the notebook). The notebook uses the columns `lambda` (vacuum Å), `depth` (fractional line depth, used for the initial amplitude) and `line_id`.
- **`wavelength_centers.csv`**: columns `order`, `NEID_wl_center`, `EXPRES_wl_center` (Å). Used to give each fitted order an `order_number` that is the same for NEID and EXPRES.
- **`coadds.py`, `bulk_line_fitting.py`** (this directory): imported for the data loading and the fits.

### Output files

#### `line_fit_results_neid_expres_overlap_2024_fitrange_p15_v2.pkl`

Written into this directory and overwritten on each run. Load with `pickle.load`; this needs numpy (and astropy installed, for some value types). It holds a list with one dict per date, in date-key order:

- `'index'`: the date key (`'0000'`, …) in the coadds file.
- `'overlap_mid'`: mid-time of the NEID–EXPRES overlap, ISO string (UTC).
- `'NEID_fits'`, `'EXPRES_fits'`: lists with one dict per (line, order) fit. A line can appear more than once per date if it lies in more than one order, and lines whose fits failed are missing, so the lists can differ in length between spectrographs and dates. Match fits by `line_string` (or `line_wl` and `order_number`).

Keys of each fit dict (velocities in km/s; "refit" means the second fit, on the detrended flux):

- `line_wl`: line-list wavelength (vacuum Å); `line_id`, `line_depth`: from the line list.
- `order`: order index in the file. For NEID this counts all orders, so it is **not** the same index as EXPRES; use `order_number` to compare orders.
- `order_number`: the `order` value in `wavelength_centers.csv` whose center is closest to this order's median wavelength (the same for both spectrographs).
- `line_string`: `f'{line_wl}_{order_number}'`.
- `cen_wl_order`: median wavelength of the order (Å).
- `amp`, `cen`, `wid`, `bas`, `slope`: refit parameters. `amp` is the Gaussian's area in velocity (detrended flux × km/s), ≤ 0 for absorption; `cen` is the center offset from `line_wl` (km/s, within ±2); `wid` is sigma (km/s); `bas` and `slope` are the detrended baseline (near 1) and its slope (per km/s).
- `bas0`, `slope0`: baseline (flux units) and slope (flux per km/s) of the first fit, on the raw flux.
- `*_err` (`amp_err`, `cen_err`, `wid_err`, `bas_err`, `slope_err`, `bas0_err`, `slope0_err`): lmfit standard errors; `None` when lmfit couldn't estimate them.
- `s2n`: array of per-pixel S/N (flux/err) in the fit window.
- `chi2`, `bic`, `r`: chi-square, BIC and R² of the refit.
- `line_center_index`: pixel index in the order closest to `line_wl`.

### Caveats for anyone using the outputs

- **Refit weights.** The refit on the detrended flux uses weights from the original, not detrended, errors (as in the original notebook). The flux is divided by a baseline of roughly the flux level, so the refit's weights are not 1/err² of the data it fits. Across the narrow window the baseline changes little, so the relative weights, and so the parameter values, are nearly the same as with the detrended errors. But the refit's `chi2` and `bic` aren't on the usual scale. lmfit's default rescaling of the covariance by the reduced chi-square largely compensates in the `*_err` values.
- **Bounds.** `cen` is bounded to ±2 km/s and `amp` to ≤ 0, so some fits may sit at a bound; check before using them.
- **Centers.** Centers include each instrument's wavelength zero point and convective blueshift; compare changes, not absolute values.
- **Not continuum-normalized.** The baseline is fitted only within ±`fit_range`, so blends and wings within the window affect it.
- The set of dates, lines and fits can change if the coadds file or the line list changes.
