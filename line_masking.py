# Moved here from read_coadds_multidates-werr-gaussfit.ipynb (build_line_template, find_blend_mask, merge_ranges, in_ranges) 2026-12-12 with Claude Opus 5.5 (claude-opus-5-5).
"""Masks for other absorption lines (solar or telluric) inside a line's Gaussian fit window.

The masks are found once per line, on a median template of all dates (build_line_template),
by find_blend_mask, and applied to every date and to both spectrographs, so the set of fitted
pixels is the same on every date and does not add date-to-date scatter.

build_line_template: median continuum-normalized spectrum around a line over several dates.
find_blend_mask: wavelength ranges of other lines in the fit window of a template.
merge_ranges, in_ranges: helpers for lists of (wmin, wmax) ranges.
"""
import numpy as np
from scipy.signal import find_peaks, peak_widths

from continuum import fit_linear_continuum, default_cont_windows


def build_line_template(spectra, line_center, line_halfwidth, cont_windows=None, cont_width=None, margin=1.0,
                        **cont_kwargs):
    """Median continuum-normalized spectrum around a line, over several dates.

    spectra: list of (wave, flux, err), one per date. Each is divided by its linear continuum (fit_linear_continuum,
    the same windows and settings as the Gaussian fit), interpolated onto the first date's wavelength grid (the grids
    differ slightly between dates) and the median is taken pixel by pixel. Pixels that are NaN on a date are left out
    of that date. Returns (wave, median normalized flux) over line_center +/- (line_halfwidth + margin); the margin
    lets find_blend_mask see lines at the edges of the fit window."""
    cont_windows = default_cont_windows(line_center, line_halfwidth, cont_windows, cont_width)
    cont_kwargs.setdefault('noise_correct', True)
    ref = None
    stack = []
    for w, f, e in spectra:
        w, f, e = (np.asarray(a, float) for a in (w, f, e))
        c = fit_linear_continuum(w, f, e, windows=cont_windows, **cont_kwargs)['continuum']
        o = np.argsort(w)
        w, y = w[o], (f / c)[o]
        ok = np.isfinite(w) & np.isfinite(y) & np.isfinite(e[o]) & (e[o] > 0)
        if ok.sum() < 2:
            continue
        if ref is None:
            ref = w[ok & (np.abs(w - line_center) <= line_halfwidth + margin)]
        yi = np.interp(ref, w[ok], y[ok], left=np.nan, right=np.nan)
        valid = np.interp(ref, w, ok.astype(float), left=0.0, right=0.0)     #< 1 next to a NaN pixel
        yi[valid < 0.999] = np.nan
        stack.append(yi)
    return ref, np.nanmedian(np.array(stack), axis=0)


def find_blend_mask(wave, norm_flux, line_center, line_halfwidth, min_depth=0.01, k=5.0, protect=1.0,
                    protect_halfwidth=None, width_factor=1.25, edge=0.5):
    """Wavelength ranges of other absorption lines (solar or telluric) within line_center +/- line_halfwidth of a
    high-S/N, continuum-normalized spectrum (normally a median template from build_line_template).

    Another line is a local minimum of the spectrum with a prominence (depth below the higher of the two neighboring
    maxima, as in scipy.signal.find_peaks) of at least max(min_depth, k * noise), where the noise comes from the
    pixel-to-pixel second differences. Each one is masked over its minimum +/- width_factor * FWHM (the FWHM measured
    at half its prominence), which covers its wings. Minima up to `edge` A outside the window are included, since
    their wings can reach into it. The line's own wings rise steadily away from its core and have no local minimum,
    so they are not masked however non-Gaussian they are.

    The line itself is the local minimum closest to line_center, in units of its FWHM. Its core, within
    protect * FWHM / 2.355 (protect "sigmas" of its measured FWHM) of that minimum, or within protect_halfwidth A of
    line_center if given, is never masked, and masks stop at its edge. A line blended with the core, or one that only makes a shoulder (no local
    minimum) on the line's wing, is not found. Use protect_halfwidth when the measured FWHM takes in neighboring
    lines (strong lines with shoulders on their wings, such as Mg b).

    Returns a sorted list of non-overlapping (wmin, wmax) ranges within the window (empty if none)."""
    wave = np.asarray(wave, float)
    y = np.asarray(norm_flux, float)
    o = np.argsort(wave)
    wave, y = wave[o], y[o]
    ext = np.isfinite(wave) & np.isfinite(y) & (np.abs(wave - line_center) <= line_halfwidth + edge)
    x, f = wave[ext], y[ext]
    win = np.abs(x - line_center) <= line_halfwidth
    if win.sum() < 10:
        return []
    d2 = f[1:-1] - 0.5 * (f[:-2] + f[2:])
    noise = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(1.5)
    peaks, props = find_peaks(-f, prominence=max(min_depth, k * noise))
    if peaks.size == 0:
        return []
    _, _, left_ip, right_ip = peak_widths(-f, peaks, rel_height=0.5,
                                         prominence_data=(props['prominences'], props['left_bases'], props['right_bases']))
    dl = np.median(np.diff(x))
    idx = np.arange(x.size)
    fwhm = np.interp(right_ip, idx, x) - np.interp(left_ip, idx, x)
    lo_win, hi_win = line_center - line_halfwidth, line_center + line_halfwidth

    def ranges_for(cen, core_hw):
        ranges = []
        for pk, fw in zip(peaks, fwhm):
            xp = x[pk]
            if abs(xp - cen) <= core_hw:
                continue                                 #the line itself, or a line in its core
            lo, hi = xp - width_factor * fw, xp + width_factor * fw
            if xp > cen:
                lo = max(lo, cen + core_hw)
            else:
                hi = min(hi, cen - core_hw)
            lo, hi = max(lo, lo_win), min(hi, hi_win)
            if hi - lo > dl:
                ranges.append((float(lo), float(hi)))
        return merge_ranges(ranges)

    if protect_halfwidth is not None:
        return ranges_for(line_center, protect_halfwidth)
    #the line itself: the local minimum closest to line_center in units of its own FWHM; its core is
    #protect * FWHM / 2.355 on each side
    j = np.argmin(np.abs(x[peaks] - line_center) / fwhm)
    if abs(x[peaks[j]] - line_center) > fwhm[j]:
        return ranges_for(line_center, 0.0)             #no minimum near the nominal center
    return ranges_for(x[peaks[j]], protect * fwhm[j] / 2.3548)


def merge_ranges(ranges):
    """Union of (wmin, wmax) ranges, sorted, with overlapping ones merged."""
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def in_ranges(wave, ranges):
    """Boolean array: wave inside any of the (wmin, wmax) ranges."""
    wave = np.asarray(wave, float)
    m = np.zeros(wave.shape, bool)
    for a, b in (ranges or []):
        m |= (wave >= a) & (wave <= b)
    return m
