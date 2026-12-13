# Moved here from read_coadds_multidates-werr-gaussfit.ipynb (fit_linear_continuum, default_cont_windows) 2026-12-12 with Claude Opus 5.5 (claude-opus-5-5).
"""Linear continuum fit used for the line measurements in this directory.

fit_linear_continuum: linear upper-envelope continuum (percentile in bins, then a weighted
    linear fit with asymmetric clipping).
default_cont_windows: the continuum windows the Gaussian fits use when none are given.
"""
from statistics import NormalDist

import numpy as np


def fit_linear_continuum(wave, flux, err, windows=None, nbins=20, percentile=90,
                         sigma_lower=1.0, sigma_upper=3.0, max_iter=20,
                         min_bins=3, noise_correct=False):
    """
    Fit a linear continuum to an absorption-line spectrum.

    Step 1: split the usable pixels into `nbins` wavelength bins and take the
            `percentile`-th flux in each bin (upper envelope), so absorption
            lines inside a bin are ignored.
    Step 2: error-weighted linear fit to the bin points with asymmetric
            sigma clipping: bins below the line by more than sigma_lower
            (still line-contaminated) are rejected; bins above are only
            rejected beyond sigma_upper (emission / cosmic rays).

    Parameters
    ----------
    wave, flux, err : array_like
    windows : list of (wmin, wmax), optional
        Restrict the fit to these wavelength ranges.
    nbins : int
        Number of bins. Each bin should be wider than a typical line but
        small enough that several bins are line-free.
    percentile : float
        Flux percentile taken in each bin (higher = more line rejection,
        but more upward bias from noise).
    sigma_lower, sigma_upper : float
        Asymmetric clipping thresholds for the bin points.
    noise_correct : bool
        If True, subtract the expected upward bias of the percentile from
        pure Gaussian noise (z_q * median err) from each bin point. Helps at
        low S/N; can over-correct at high S/N.

    At very high S/N the formal bin errors are far smaller than real structure
    (line wings, weak lines, blaze residuals), and clipping in units of them
    would reject almost every bin. When it would leave fewer than min_bins,
    the clipping is redone in units of sqrt(err^2 + s^2), with s the robust
    (MAD) scatter of the residuals; if that still leaves too few, the
    min_bins highest bins are kept. 'clip_fallback' in the result says
    whether this happened.

    Returns
    -------
    dict: continuum, continuum_err, slope, intercept, wave0, cov,
          bin_wave, bin_flux, bin_err, bin_used, chi2_red, clip_fallback
    """
    wave = np.asarray(wave, float)
    flux = np.asarray(flux, float)
    err = np.asarray(err, float)

    good = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    if windows is not None:
        in_win = np.zeros_like(good)
        for wmin, wmax in windows:
            in_win |= (wave >= wmin) & (wave <= wmax)
        good &= in_win

    # --- Step 1: upper-envelope points in bins of equal pixel number ---
    idx = np.where(good)[0]
    idx = idx[np.argsort(wave[idx])]
    q = percentile / 100.0
    z = NormalDist().inv_cdf(q)
    # std of a sample quantile for Gaussian noise: sqrt(q(1-q))/pdf(z) * sigma/sqrt(n)
    qfac = np.sqrt(q * (1 - q)) / NormalDist().pdf(z)

    bw, bf, be = [], [], []
    for chunk in np.array_split(idx, nbins):
        if len(chunk) < 3:
            continue
        e = np.median(err[chunk])
        level = np.percentile(flux[chunk], percentile)
        if noise_correct:
            level -= z * e
        bw.append(np.median(wave[chunk]))
        bf.append(level)
        be.append(qfac * e / np.sqrt(len(chunk)))
    bw, bf, be = map(np.array, (bw, bf, be))

    if len(bw) < min_bins:
        raise ValueError(f"Only {len(bw)} usable bins; need >= {min_bins}.")

    # --- Step 2: weighted linear fit with asymmetric clipping ---
    wave0 = np.mean(bw)
    x = bw - wave0
    used = np.ones(len(bw), bool)
    clip_fallback = False
    for _ in range(max_iter):
        coeffs = np.polyfit(x[used], bf[used], 1, w=1.0 / be[used])
        resid = bf - np.polyval(coeffs, x)
        r = resid / be
        new = (r > -sigma_lower) & (r < sigma_upper)
        if new.sum() < min_bins:
            #formal errors too small for the real structure: clip in units of the robust scatter of the residuals instead
            #(previously the fit silently kept every bin here, so clipping was switched off at high S/N)
            clip_fallback = True
            s_rob = 1.4826 * np.median(np.abs(resid[used] - np.median(resid[used])))
            r = resid / np.sqrt(be**2 + s_rob**2)
            new = (r > -sigma_lower) & (r < sigma_upper)
            if new.sum() < min_bins:
                #still too few: keep the min_bins highest bins (upper envelope)
                new = np.zeros(len(bw), bool)
                new[np.argsort(resid)[-min_bins:]] = True
        if np.array_equal(new, used):
            break
        used = new

    coeffs, cov = np.polyfit(x[used], bf[used], 1, w=1.0 / be[used], cov='unscaled')
    slope, intercept = coeffs
    r = (bf[used] - np.polyval(coeffs, x[used])) / be[used]
    chi2_red = np.sum(r**2) / max(used.sum() - 2, 1)

    xf = wave - wave0
    continuum = slope * xf + intercept
    continuum_err = np.sqrt(cov[0, 0] * xf**2 + 2 * cov[0, 1] * xf + cov[1, 1])

    return {'continuum': continuum, 'continuum_err': continuum_err,
            'slope': slope, 'intercept': intercept, 'wave0': wave0, 'cov': cov,
            'bin_wave': bw, 'bin_flux': bf, 'bin_err': be, 'bin_used': used,
            'chi2_red': chi2_red, 'clip_fallback': clip_fallback}


def default_cont_windows(line_center, line_halfwidth, cont_windows=None, cont_width=None):
    """The continuum windows fit_gaussian_line uses: cont_windows if given, else line_halfwidth..line_halfwidth+cont_width
    on each side (cont_width defaults to line_halfwidth)."""
    if cont_windows is not None:
        return cont_windows
    cw = line_halfwidth if cont_width is None else cont_width
    return [(line_center - line_halfwidth - cw, line_center - line_halfwidth),
            (line_center + line_halfwidth, line_center + line_halfwidth + cw)]
