from pathlib import Path

import numpy as np
from astropy.table import Table


root = Path(__file__).resolve().parent

observed = Table.read(
    root / "circular_moffat_analysis" / "results" / "simple_analysis"
    / "differential_number_counts.ecsv"
)
corrected = Table.read(
    root / "completeness_correction" / "corrected_bins.csv",
    format="ascii.csv",
)
fit_low, fit_high = observed.meta["fit_range"]
area = observed.meta["area_deg2"]


def print_chi2(label, magnitude, density, sigma_log):
    magnitude = np.asarray(magnitude)
    density = np.asarray(density)
    sigma_log = np.asarray(sigma_log)

    use = (
        (magnitude >= fit_low) & (magnitude <= fit_high)
        & np.isfinite(density) & (density > 0)
        & np.isfinite(sigma_log) & (sigma_log > 0)
    )
    x = magnitude[use]
    y = np.log10(density[use])
    dof = len(x) - 2
    if dof <= 0:
        raise ValueError("At least three valid bins are required.")

    # Reproduce the unweighted fit shown in the figures.
    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (slope * x + intercept)

    # Diagonal approximation using the vertical error bars in log space.
    chi2 = np.sum((residuals / sigma_log[use])**2)
    print(f"{label}: slope = {slope:.4f}, chi2 = {chi2:.2f}, "
          f"dof = {dof}, reduced chi2 = {chi2 / dof:.2f}")


print_chi2(
    "Observed",
    observed["magnitude_centre"],
    observed["density_deg2_mag"],
    observed["log_error_mc"],
)

bin_width = corrected["mag_upper"] - corrected["mag_lower"]
bin_centre = (corrected["mag_lower"] + corrected["mag_upper"]) / 2
corrected_density = corrected["corrected"] / (area * bin_width)

# Convert the combined MC count error to a log10 error, as in the plot.
corrected_sigma_log = (
    corrected["count_combined_sd"] / (np.log(10) * corrected["corrected"])
)
print_chi2("Corrected", bin_centre, corrected_density, corrected_sigma_log)
