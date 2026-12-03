# Euclidean slope recovery

Run `python euclidean_slope_recovery.py` with NumPy and Astropy installed.
The script prints the fitted slope and writes `bin_counts.csv` beside the script.

1. Read the observed differential-count table for the bin edges and fit range.
2. Give each artificial galaxy a weight of `10 ** (0.6 * (magnitude_in - 20))`.
   The injections sample the input magnitude bins equally, and the weights
   represent the increasing number of faint galaxies in a Euclidean model.
3. Sum weights from final count recoveries in bins of **measured** aperture
   magnitude. An injection can land in a different bin from where it started.
4. Divide the weighted sums by bin width and fit their base-10 logarithms.
   Repeat the calculation on resampled injections to estimate the uncertainty
   due to the finite injection sample.

`bin_counts.csv` shows the raw sum of weights in each output bin and the
relative input and recovered counts. Both relative columns are separately
scaled to 100 in the first bin. `observed_count` gives the actual number of
sources in the same bin for reference. It does not enter the recovered fit.

The result applies to the profile and size mixture in the injection file,
with equal weight for those groups at a given input magnitude. The bootstrap
captures sampling uncertainty within this experiment.
