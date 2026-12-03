# Observed counts compared with the SDSS northern stripe

Run `python3 yasuda_comparison/compare_counts.py` from the project root with NumPy, Astropy and Matplotlib installed. The script reads the existing simple-photometry tables and writes comparison.csv and comparison.png beside the script.

## Sample and units

The five differential bins cover 18.5 ≤ m < 21. The lower bound follows our existing fit range. Yasuda et al. describe their r* counts as reliable up to magnitude 21. Their northern area for these bins is 149 deg², about 2,832 times our unmasked area of 0.0526073 deg². We use their published normalized counts from Table 2 (column for r*, per deg² per 0.5 mag). Dividing by 0.5 converts these to counts per deg² per mag. Multiplying the original table values by our area gives the expected number per bin in a field of our size at the SDSS mean density. We apply no vertical shift or completeness correction. [Yasuda et al., Sections 4–5 and Table 2](https://arxiv.org/pdf/astro-ph/0105545#page=44)

## Reading the figure and table

The upper panel shows log differential density and separate unweighted straight-line fits at identical bin centres. The lower panel shows the ratio of linear densities. A value of one indicates equal density. The bounds and centre columns are in magnitudes. The count column gives our actual sample size per bin. The two density columns are per deg² per mag. The density_error_mc and log_error_mc columns give our catalogue's Monte Carlo uncertainties in linear units and dex, respectively. The ratio error bars propagate only our Monte Carlo error, treating the SDSS density as fixed. They omit field-to-field variation and classification uncertainty. The expected_in_field column gives expected objects per bin. The our_unknown_count column counts included objects without a positive stellar or extended classification.

## Interpretation

Across the five bins our sample contains 368 objects compared with 163.83 expected at the SDSS mean, giving an overall ratio of 2.25. Individual ratios range from 1.98 to 2.50. Descriptive slopes are 0.392 and 0.394 dex per mag for our sample and SDSS, respectively. The original local slope uncertainty for the wider interval 18.5–22 does not apply to these five-bin fits.

Our sample retains 302 objects of unknown class in this interval. Unknown objects may include real galaxies. Yasuda use a galaxy-selected sample with extinction-corrected Petrosian magnitudes, while ours uses aperture photometry. No photometric-system transformation was applied. Sample selection, calibration, aperture flux differences and genuine field-to-field variation all limit interpretation of the density ratio. These aggregate tables do not quantify which effect dominates.
