# Created 2026-12-12 with Claude Opus 5.5 (claude-opus-5-5): line measurements moved here from read_coadds_multidates-werr-h-alpha.ipynb (equivalent_width, measure_equivalent_width) and read_coadds_multidates-werr-gaussfit.ipynb (Gaussian fits).
"""Line measurements on a spectrum normalized by a linear continuum (continuum.fit_linear_continuum).

Equivalent widths:
    equivalent_width: EW over line_center +/- line_halfwidth, with analytic and Monte Carlo errors.
    measure_equivalent_width: simple EW over the whole input range (no errors).

Gaussian fits:
    fit_gaussian_line: fit (base or 1) - amp * exp(-(x - cen)^2 / (2 sig^2)) to the continuum-normalized flux, with
        optional masks for other lines (see line_masking) and covariance and Monte Carlo errors.
    gauss_absorption: the model; gauss_params: the names of the three main parameters.
"""
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter, savgol_coeffs

from continuum import fit_linear_continuum, default_cont_windows
from line_masking import in_ranges

C_KMS = 299792.458


#----- equivalent widths

#create a function that measures equivalent widths of broad lines like H-alpha
def measure_equivalent_width(wavelength, flux, error):
    #measure continuum level
    continuum_level_dict=fit_linear_continuum(wavelength, flux, error)
    continuum_level = continuum_level_dict['continuum']


    # Calculate the equivalent width
    eq_width = np.sum((1 - flux / continuum_level) * np.gradient(wavelength))
    return eq_width


def equivalent_width(wave, flux, err, line_center, line_halfwidth,
                     cont_windows=None, cont_width=None, rv=0.0,
                     scale_cont_err=True, n_mc=0, seed=None, interp_bad=True,
                     mc_smooth=11, **cont_kwargs):
    """
    Equivalent width of a (broad) spectral line, EW = sum (1 - F/Fc) dlambda,
    with a linear continuum from fit_linear_continuum.

    Parameters
    ----------
    wave, flux, err : array_like
    line_center : float
        Rest wavelength of the line (same units as wave), e.g. 6562.808 for
        H-alpha in air, 6564.614 in vacuum.
    line_halfwidth : float
        EW is integrated over line_center +/- line_halfwidth. For a broad line
        this should include the wings.
    cont_windows : list of (wmin, wmax), optional
        Wavelength ranges for the continuum fit. If None, uses
        [center - halfwidth - cont_width, center - halfwidth] and
        [center + halfwidth, center + halfwidth + cont_width].
    cont_width : float, optional
        Width of each default continuum window. Defaults to line_halfwidth.
    rv : float
        Radial velocity in km/s; line center and default windows are shifted by it.
    scale_cont_err : bool
        If True, inflate the continuum covariance by the reduced chi^2 of
        the continuum fit when it is > 1.
    n_mc : int
        If > 0, also estimate the EW error by Monte Carlo (recommended,
        e.g. n_mc=200). Returned as 'ew_err_mc'. Each draw adds noise with
        the given errors to a smoothed copy of the spectrum (Savitzky-Golay,
        mc_smooth pixels, quadratic) and redoes the continuum fit and EW. The
        smoothed copy keeps a known fraction kappa of the noise variance, so the
        scatter of the draws is divided by sqrt(1 + kappa). (Adding noise to the
        unsmoothed data counts its noise twice; the old fix of dividing by
        sqrt(2) underestimated the error by 15-25% in the fake-spectrum test.)
    mc_smooth : int
        Odd window (pixels) of the smoothing used by the Monte Carlo. Should be
        narrower than the narrowest line, in pixels.
    seed : int, optional
        Random seed for the Monte Carlo.
    interp_bad : bool
        If True, linearly interpolate flux and err over bad (NaN / err<=0)
        pixels inside the line window, so gaps don't lower the EW. The pixel
        on each side of a gap is also replaced, since gap edges are often
        corrupted. The number filled is returned as 'n_interp'.
    **cont_kwargs
        Passed to fit_linear_continuum (nbins, percentile, sigma_lower, ...).
        noise_correct defaults to True here, since an upward-biased continuum
        directly biases the EW.

    Returns
    -------
    dict: ew, ew_err, ew_err_mc, ew_err_flux, ew_err_cont, line_mask, n_interp,
          cont (the full fit_linear_continuum result), normalized_flux, normalized_err
    Positive EW = absorption.
    """
    wave = np.asarray(wave, float)
    flux = np.asarray(flux, float)
    err = np.asarray(err, float)

    center = line_center * (1 + rv / C_KMS)
    if cont_windows is None:
        cw = line_halfwidth if cont_width is None else cont_width
        cont_windows = [(center - line_halfwidth - cw, center - line_halfwidth),
                        (center + line_halfwidth, center + line_halfwidth + cw)]

    cont_kwargs.setdefault('noise_correct', True)
    cont = fit_linear_continuum(wave, flux, err, windows=cont_windows, **cont_kwargs)
    c = cont['continuum']

    # pixel widths (works for non-uniform wavelength grids)
    order = np.argsort(wave)
    dlam = np.empty_like(wave)
    dlam[order] = np.gradient(wave[order])

    good = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    in_win = np.isfinite(wave) & (np.abs(wave - center) <= line_halfwidth)

    # fill gaps inside the line window by linear interpolation
    n_interp = 0
    if interp_bad and (in_win & ~good).any():
        # grow the bad mask by one pixel on each side (in wavelength order)
        bad_sorted = ~good[order]
        grown_sorted = np.convolve(bad_sorted, np.ones(3), mode='same') > 0
        bad_grown = np.empty_like(good)
        bad_grown[order] = grown_sorted
        fill = in_win & bad_grown
        ok = np.where(good & ~bad_grown)[0]
        if ok.size >= 2:
            ok = ok[np.argsort(wave[ok])]
            flux = flux.copy()
            err = err.copy()
            flux[fill] = np.interp(wave[fill], wave[ok], flux[ok])
            err[fill] = np.interp(wave[fill], wave[ok], err[ok])
            good = good | fill
            n_interp = int(fill.sum())

    line = good & in_win
    if line.sum() < 2:
        raise ValueError("Fewer than 2 good pixels in the line window.")

    f, e, cl, dl = flux[line], err[line], c[line], dlam[line]
    x = wave[line] - cont['wave0']

    ew = np.sum((1 - f / cl) * dl)

    # flux noise (uncorrelated pixels)
    var_flux = np.sum((e / cl * dl) ** 2)

    # continuum uncertainty (fully correlated across the line): J cov J^T
    # d(EW)/dc_i = f_i / c_i^2 * dl_i ; c_i = slope * x_i + intercept
    dEW_dc = f / cl ** 2 * dl
    J = np.array([np.sum(dEW_dc * x), np.sum(dEW_dc)])  # [slope, intercept]
    cov = cont['cov'] * (max(cont['chi2_red'], 1.0) if scale_cont_err else 1.0)
    var_cont = J @ cov @ J

    norm = flux / c
    norm_err = np.abs(norm) * np.sqrt((err / flux) ** 2 + (cont['continuum_err'] / c) ** 2)

    ew_err_mc = np.nan
    if n_mc > 0:
        rng = np.random.default_rng(seed)
        e_safe = np.where(good, err, 0.0)
        #smoothed copy of the spectrum, in wavelength order, with gaps filled for the filter and put back afterwards
        kappa = np.sum(savgol_coeffs(mc_smooth, 2) ** 2)
        fs = np.where(good, flux, np.nan)[order]
        oks = np.isfinite(fs)
        fs_filled = np.interp(np.arange(fs.size), np.where(oks)[0], fs[oks])
        base = np.empty_like(flux)
        base[order] = savgol_filter(fs_filled, mc_smooth, 2)
        base = np.where(good, base, np.nan)
        ews = []
        for _ in range(n_mc):
            fp = base + rng.normal(0.0, 1.0, flux.shape) * e_safe
            cp = fit_linear_continuum(wave, fp, err, windows=cont_windows, **cont_kwargs)['continuum']
            ews.append(np.sum((1 - fp[line] / cp[line]) * dl))
        ew_err_mc = np.std(ews, ddof=1) / np.sqrt(1 + kappa)

    return {'ew': ew, 'ew_err': np.sqrt(var_flux + var_cont), 'ew_err_mc': ew_err_mc,
            'ew_err_flux': np.sqrt(var_flux), 'ew_err_cont': np.sqrt(var_cont),
            'line_mask': line, 'n_interp': n_interp, 'cont': cont,
            'normalized_flux': norm, 'normalized_err': norm_err}


#----- Gaussian fits

gauss_params = ['amp', 'cen', 'sig']     #the three fitted parameters compared between instruments and lines, in this order
#with fit_baseline=True a fourth parameter, 'base', is also fitted (the level the Gaussian hangs from; 1 otherwise)


def gauss_absorption(x, amp, cen, sig, base=1.0):
    """Continuum-normalized Gaussian absorption line: base - amp * exp(-(x - cen)^2 / (2 sig^2)), with base = 1
    unless a baseline is fitted."""
    return base - amp * np.exp(-0.5 * ((x - cen) / sig) ** 2)


def _fit_gauss_normalized(x, y, ey, center, halfwidth, p0=None, fit_base=False):
    """Weighted least-squares Gaussian fit to normalized flux, with a fitted baseline level if fit_base.
    Returns popt (amp, cen, sig[, base]), pcov, reduced chi^2."""
    dl = np.median(np.diff(np.sort(x)))
    if p0 is None:
        top = np.percentile(y, 95) if fit_base else 1.0      #starting baseline: the highest flux in the window
        near = np.abs(x - center) <= 0.5 * halfwidth
        i_min = np.where(near)[0][np.argmin(y[near])] if near.any() else np.argmin(y)
        amp0 = np.clip(top - y[i_min], 0.01, 1.5)
        area = np.sum(top - y) * dl                     #EW-like area, to estimate sigma
        sig0 = np.clip(area / (amp0 * np.sqrt(2 * np.pi)), 2 * dl, halfwidth)
        p0 = [amp0, x[i_min], sig0] + ([top] if fit_base else [])
    lo, hi = [0.0, center - halfwidth, 0.5 * dl], [2.0, center + halfwidth, 2 * halfwidth]
    if fit_base:
        lo, hi = lo + [0.0], hi + [1.5]
    p0 = np.clip(p0, np.array(lo) + 1e-12, np.array(hi) - 1e-12)
    popt, pcov = curve_fit(gauss_absorption, x, y, p0=p0, sigma=ey, absolute_sigma=True,
                           bounds=(lo, hi), maxfev=20000)
    redchi = np.sum(((y - gauss_absorption(x, *popt)) / ey) ** 2) / max(len(x) - len(popt), 1)
    return popt, pcov, redchi


def fit_gaussian_line(wave, flux, err, line_center, line_halfwidth,
                      cont_windows=None, cont_width=None, mask_ranges=None, fit_baseline=False, n_mc=0,
                      seed=None, mc_smooth=11, **cont_kwargs):
    """
    Fit a Gaussian absorption line to a spectrum normalized by a linear continuum.

    The continuum comes from fit_linear_continuum (upper envelope, as for the
    equivalent widths), the flux is divided by it, and
        1 - amp * exp(-(wave - cen)^2 / (2 sig^2))
    is fitted to the good pixels within line_center +/- line_halfwidth, outside
    mask_ranges, weighted by the normalized errors. NaN / bad pixels are left out
    of the fit. With fit_baseline, the 1 is replaced by a fitted level `base`.

    Parameters
    ----------
    wave, flux, err : array_like
    line_center : float
        Nominal line wavelength (same units as wave); starting guess and the
        middle of the fit window.
    line_halfwidth : float
        The Gaussian is fitted over line_center +/- line_halfwidth.
    cont_windows : list of (wmin, wmax), optional
        Continuum windows. If None, uses line_halfwidth..line_halfwidth+cont_width
        on each side (cont_width defaults to line_halfwidth).
    mask_ranges : list of (wmin, wmax), optional
        Wavelength ranges left out of the Gaussian fit (other absorption lines in
        the window; see find_blend_mask). They do not affect the continuum fit.
    fit_baseline : bool
        If True, fit base - amp * exp(...) instead of 1 - amp * exp(...). Use it
        when the fit window covers only the core of a line with broad wings, so
        the flux at the window edges is well below the continuum (H-beta,
        H-gamma); amp is then the depth below `base`, not below the continuum.
    n_mc : int
        If > 0, also estimate the parameter errors by Monte Carlo: each draw adds
        noise with the given errors to a Savitzky-Golay-smoothed copy of the
        spectrum (mc_smooth pixels, quadratic), redoes the continuum fit and the
        Gaussian fit, and the scatter is divided by sqrt(1 + kappa), where kappa
        is the fraction of the noise variance the smoothed copy keeps. This
        includes the continuum uncertainty; the covariance errors do not.
    **cont_kwargs
        Passed to fit_linear_continuum (nbins, percentile, ...); noise_correct
        defaults to True.

    Returns
    -------
    dict with
        amp, cen, sig            : best fit (amp is the depth as a fraction of the
                                   continuum, measured from base; cen and sig in
                                   wavelength units)
        base                     : fitted baseline (fraction of the continuum); 1
                                   with NaN errors if fit_baseline is False
        amp_err_cov, ...         : 1-sigma errors from the fit covariance, inflated
                                   by sqrt(reduced chi^2) when it is > 1
        amp_err_mc, ...          : Monte Carlo 1-sigma errors (NaN if n_mc=0)
        redchi                   : reduced chi^2 of the Gaussian fit (>> 1 when the
                                   line is not Gaussian, e.g. H-alpha, Na D)
        success                  : False if the fit failed (then all values are NaN)
        line_mask (pixels used in the fit), blend_mask (pixels in the window left
        out by mask_ranges), cont (fit_linear_continuum result), normalized_flux,
        normalized_err
    """
    wave = np.asarray(wave, float)
    flux = np.asarray(flux, float)
    err = np.asarray(err, float)

    cont_windows = default_cont_windows(line_center, line_halfwidth, cont_windows, cont_width)
    cont_kwargs.setdefault('noise_correct', True)
    cont = fit_linear_continuum(wave, flux, err, windows=cont_windows, **cont_kwargs)
    c = cont['continuum']

    good = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    window = np.abs(wave - line_center) <= line_halfwidth
    blend = window & in_ranges(wave, mask_ranges)
    line = good & window & ~blend
    out = {'line_mask': line, 'blend_mask': blend, 'cont': cont, 'normalized_flux': flux / c, 'normalized_err': err / c,
           'success': False, 'redchi': np.nan}
    pars = gauss_params + (['base'] if fit_baseline else [])
    for p in gauss_params + ['base']:
        out[p] = out[p + '_err_cov'] = out[p + '_err_mc'] = np.nan
    if not fit_baseline:
        out['base'] = 1.0
    if line.sum() < 5:
        return out

    x, y, ey = wave[line], flux[line] / c[line], err[line] / c[line]
    try:
        popt, pcov, redchi = _fit_gauss_normalized(x, y, ey, line_center, line_halfwidth, fit_base=fit_baseline)
    except (RuntimeError, ValueError):
        return out
    perr = np.sqrt(np.diag(pcov)) * np.sqrt(max(redchi, 1.0))
    out.update(success=True, redchi=redchi)
    for k, p in enumerate(pars):
        out[p], out[p + '_err_cov'] = popt[k], perr[k]

    if n_mc > 0:
        rng = np.random.default_rng(seed)
        order = np.argsort(wave)
        kappa = np.sum(savgol_coeffs(mc_smooth, 2) ** 2)
        fs = np.where(good, flux, np.nan)[order]
        oks = np.isfinite(fs)
        fs_filled = np.interp(np.arange(fs.size), np.where(oks)[0], fs[oks])
        smooth_flux = np.empty_like(flux)
        smooth_flux[order] = savgol_filter(fs_filled, mc_smooth, 2)
        e_safe = np.where(good, err, 0.0)
        draws = []
        for _ in range(n_mc):
            fp = np.where(good, smooth_flux + rng.normal(0.0, 1.0, flux.shape) * e_safe, np.nan)
            cp = fit_linear_continuum(wave, fp, err, windows=cont_windows, **cont_kwargs)['continuum']
            try:
                pp, _, _ = _fit_gauss_normalized(x, fp[line] / cp[line], err[line] / cp[line],
                                                 line_center, line_halfwidth, p0=popt, fit_base=fit_baseline)
                draws.append(pp)
            except (RuntimeError, ValueError):
                pass
        if len(draws) >= 5:
            sd = np.std(np.array(draws), axis=0, ddof=1) / np.sqrt(1 + kappa)
            for k, p in enumerate(pars):
                out[p + '_err_mc'] = sd[k]
    return out
