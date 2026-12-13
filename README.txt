Files in this directory

README.txt
This file: a short description of each file listed here.

CLAUDE.md
Instructions for Claude Code in this directory: keep notebook_readme.md up to date when a notebook changes, and keep
README.txt up to date when a file is created or changed.

notebook_readme.md
Detailed documentation of the analysis notebooks: what they do, their input files, and the format of their output files.

coadds_outputs_2024.h5
Daily solar coadds from NEID and EXPRES (wavelengths, fluxes, uncertainties per order), the input to the notebooks below.

read_coadds_multidates-werr-h-alpha.ipynb
Measures equivalent widths of H-alpha, Na D, Mg b, H-beta, H-gamma, K I 7699 and Fe I telluric-test lines in the daily coadds,
compares NEID with EXPRES and the lines with each other, and tests whether the variations are telluric. Writes ew_results_2024.csv/.pkl.

read_coadds_multidates-werr-gaussfit.ipynb
Same lines as the EW notebook, but fits a Gaussian (amplitude, center, sigma) over each line's core, with other lines in the
window masked, and compares the fitted parameters. Writes gauss_results_2024.csv/.pkl.

read_coadds_multidates-werr-streamlines.ipynb
Fits lines from an RV line list in the NEID and EXPRES coadds on the overlapping dates and saves the fits to
line_fit_results_neid_expres_overlap_2024_fitrange_p15.pkl.

check_streamlines_output.py
Compares two pickles from the streamlines notebook (date by date, fit by fit) and reports any differences; exits 0 if they
match. Usage: python check_streamlines_output.py REF.pkl NEW.pkl [--subset] [--rtol R] [--atol A]

coadds.py
Reads coadds_outputs_2024.h5: opens it, finds the dates with data in both spectrographs, and returns one order (or all
orders) of a date's spectrum; used by the EW and Gaussian-fit notebooks.

continuum.py
fit_linear_continuum (linear upper-envelope continuum fit) and default_cont_windows; used by the EW and Gaussian-fit notebooks.

line_fitting.py
Line measurements on a continuum-normalized spectrum: equivalent widths (equivalent_width, measure_equivalent_width) and
Gaussian fits (fit_gaussian_line, optional masks and baseline); used by the EW and Gaussian-fit notebooks.

line_masking.py
Finds other absorption lines inside a line's fit window from a median template of all dates (build_line_template,
find_blend_mask), plus range helpers; used by the Gaussian-fit notebook (and by line_fitting.py).

ew_results_2024.csv, ew_results_2024.pkl
Equivalent widths and their uncertainties per date, good-date masks, settings and correlations, from the EW notebook.

gauss_results_2024.csv, gauss_results_2024.pkl
Gaussian-fit parameters and their uncertainties per date, good-date masks, settings (including the masked ranges) and
correlations, from the Gaussian-fit notebook.
