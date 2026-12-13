# Created 2026-12-12 with Claude Opus 5.5 (claude-opus-5-5): data loading moved here from read_coadds_multidates-werr-h-alpha.ipynb and read_coadds_multidates-werr-gaussfit.ipynb.
"""Reading the daily NEID and EXPRES solar coadds (coadds_outputs_2024.h5 and its siblings).

The file has groups data['NEID'] and data['EXPRES'], each with 'wls', 'coadds' and 'uncs' groups keyed by
date key ('0000', '0001', ...), each an (n_orders, n_pixels) array (vacuum wavelengths in the solar rest frame,
flux, flux uncertainty), or an empty array for a date without data; and data['overlaps'], an (n_dates, 2) array
of the start and end JD of the NEID-EXPRES overlap on each date.

NEID has NEID_STARTING_IDX more orders at the blue end than EXPRES; after dropping them, order index i is the same
order in both spectrographs.

open_coadds: open the file.
find_overlap_dates: date keys with data in both spectrographs, and the mid-time of each overlap.
has_data: whether a date has non-empty arrays in both spectrographs.
get_order: wavelength, flux and uncertainty of one order on one date.
get_spectra: the same for all orders.
"""
import h5py
import numpy as np
from astropy.time import Time

NEID_STARTING_IDX = 9           #NEID orders to drop so that order indices match EXPRES
DEFAULT_FILE = 'coadds_outputs_2024.h5'
FIELDS = ('wls', 'coadds', 'uncs')


def open_coadds(path=DEFAULT_FILE):
    """Open the coadds HDF5 file read-only and return the h5py.File."""
    return h5py.File(path, 'r')


def find_overlap_dates(data):
    """Date keys with non-empty coadds in both NEID and EXPRES, in the file's order.

    Returns (neid_indices, expres_indices, overlap_mids): the two key lists (identical) and the mid-time of the
    NEID-EXPRES overlap on each of those dates, as an ISO string (from data['overlaps'])."""
    neid_indices = []
    expres_indices = []
    overlap_mids = []
    for i, key in enumerate(data['NEID']['coadds'].keys()):
        #there is data for that key in NEID that is not empty, the key is also in EXPRES, and the EXPRES data is not empty
        if data['NEID']['coadds'][key] is not None and len(data['NEID']['coadds'][key]) > 0:
            if key in data['EXPRES']['coadds'].keys():
                if data['EXPRES']['coadds'][key] is not None and len(data['EXPRES']['coadds'][key]) > 0:
                    neid_indices.append(key)
                    expres_indices.append(key)
                    overlap = data['overlaps'][i]
                    mid = (overlap[0] + overlap[1]) / 2
                    overlap_mids.append(Time(mid, format='jd').isot)
    return neid_indices, expres_indices, overlap_mids


def _sliced_shape(shape, start):
    """Shape of array[start:] for an array of the given shape (without reading the data)."""
    if len(shape) == 0:
        return shape
    return (max(shape[0] - start, 0),) + tuple(shape[1:])


def has_data(data, idx, neid_starting_idx=NEID_STARTING_IDX):
    """False if any of the NEID arrays (after dropping the first neid_starting_idx orders) or the EXPRES arrays
    for date key idx has shape (0,), i.e. the date has no data in one of the spectrographs."""
    for f in FIELDS:
        if _sliced_shape(data['NEID'][f][idx].shape, neid_starting_idx) == (0,):
            return False
    for f in FIELDS:
        if data['EXPRES'][f][idx].shape == (0,):
            return False
    return True


def get_order(data, spec, idx, order, neid_starting_idx=NEID_STARTING_IDX):
    """(wavelength, flux, uncertainty) of one order on date key idx, as numpy arrays.

    spec: 'NEID' or 'EXPRES'. order is the index after dropping the first neid_starting_idx NEID orders, so it is
    the same order in both spectrographs."""
    offset = neid_starting_idx if spec == 'NEID' else 0
    return tuple(np.array(data[spec][f][idx][offset + order]) for f in FIELDS)


def get_spectra(data, spec, idx, neid_starting_idx=NEID_STARTING_IDX):
    """(wavelength, flux, uncertainty) of all orders on date key idx, as (n_orders, n_pixels) numpy arrays, with the
    first neid_starting_idx NEID orders dropped."""
    offset = neid_starting_idx if spec == 'NEID' else 0
    return tuple(np.array(data[spec][f][idx][offset:]) for f in FIELDS)
