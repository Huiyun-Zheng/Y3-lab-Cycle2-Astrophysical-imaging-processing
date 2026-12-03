"""Measure how our pipeline changes an assumed Euclidean count slope."""

from pathlib import Path

from astropy.io import fits
from astropy.table import Table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RECOVERY_FILE = HERE.parent / "injection_reassessment" / "original_recovery.ecsv"
IMAGE_FILE = PROJECT / "Astro" / "Fits_Data" / "mosaic.fits"
OBSERVED_FILE = HERE.parent / "circular_moffat_analysis" / "results" / "simple_analysis" / "differential_number_counts.ecsv"

INPUT_SLOPE = 0.6
REFERENCE_MAG = 20.0
BOOTSTRAP_DRAWS = 1000
SEED = 20261127


def fit_slope(bin_centres, counts, widths):
    """Fit log10 differential counts against magnitude."""
    if np.any(counts <= 0):
        raise ValueError("Every fitted bin must have positive counts.")

    log_density = np.log10(counts / widths)
    return np.polyfit(bin_centres, log_density, 1)[0]


def recovered_counts(magnitude_out, weights, recovered, edges):
    """Sum the input weights in bins of measured aperture magnitude."""
    # Keep the upper edge exclusive, including in the last bin.
    selected = recovered & (magnitude_out < edges[-1])
    counts, _ = np.histogram(
        magnitude_out[selected], bins=edges, weights=weights[selected]
    )
    return counts


def plot_slope_comparison(centres, widths, input_counts, output_counts, observed_fit,
                          fit_range, output_slope, slope_error, observed_meta):
    """Compare count shapes after anchoring each series to its first bin."""
    ideal_density = input_counts / widths
    recovered_density = output_counts / widths
    observed_density = np.asarray(observed_fit["density_deg2_mag"], dtype=float)

    ideal_log = np.log10(ideal_density / ideal_density[0])
    recovered_log = np.log10(recovered_density / recovered_density[0])
    observed_log = np.log10(observed_density / observed_density[0])
    fit_x = np.linspace(*fit_range, 200)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.axvspan(*fit_range, color="grey", alpha=0.10, zorder=0)
    ax.plot(
        fit_x, ideal_log[0] + INPUT_SLOPE * (fit_x - centres[0]),
        "--", color="grey", linewidth=2,
        label=f"Ideal Euclidean slope = {INPUT_SLOPE:.3f}",
    )

    # Fit the intercept on the same scale as the recovered points.
    recovered_intercept = np.mean(recovered_log - output_slope * centres)
    ax.plot(
        fit_x, output_slope * fit_x + recovered_intercept, color="red", linewidth=2.5,
        label=f"Recovered slope = {output_slope:.3f} ± {slope_error:.3f}",
    )
    ax.plot(centres, recovered_log, "o", color="red", markersize=4)

    observed_slope = observed_meta["slope"]
    observed_intercept = observed_meta["intercept"] - np.log10(observed_density[0])
    ax.plot(
        fit_x, observed_slope * fit_x + observed_intercept, color="royalblue",
        linewidth=2, label=f"Observed slope = {observed_slope:.3f} "
        f"± {observed_meta['slope_error']:.3f} (MC)",
    )
    ax.plot(centres, observed_log, "o", color="royalblue", markersize=4)

    ax.set_xlabel("Magnitude, r")
    ax.set_ylabel(r"$\log_{10}(\frac{n_i}{n_1})$")
    ax.set_title("Euclidean slope flattening")

    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.savefig(HERE / "slope_flattening.png", dpi=300)
    plt.close(fig)


def main():
    # Copy the fit bins from the observed table so both fits use the same x values.
    observed = Table.read(OBSERVED_FILE)
    fit_min, fit_max = observed.meta["fit_range"]
    centres = observed["magnitude_centre"]
    fit = observed[(centres >= fit_min) & (centres <= fit_max)]
    fit.sort("magnitude_lower")
    if len(fit) < 2 or not np.allclose(fit["magnitude_upper"][:-1], fit["magnitude_lower"][1:]):
        raise ValueError("Expected at least two contiguous fitted magnitude bins.")

    edges = np.r_[fit["magnitude_lower"], fit["magnitude_upper"][-1]]
    widths = np.diff(edges)
    centres = np.asarray(fit["magnitude_centre"])

    # The injection experiment samples each profile, size and input bin equally.
    # Sorting by these columns also lets us resample each group separately.
    trials = Table.read(RECOVERY_FILE).group_by(["profile", "r_eff_pix", "mag_low"])
    group_edges = trials.groups.indices
    input_widths = trials["mag_high"] - trials["mag_low"]
    if not np.allclose(input_widths, input_widths[0]) or np.ptp(np.diff(group_edges)) != 0:
        raise ValueError("This calculation expects equal injection counts per group and equal input bin widths.")

    # Match yesterday's reassessment. Shift both magnitudes once, keep the
    # measured recovery flag, and bootstrap within the original injection cells.
    shift = 2.5 * np.log10(fits.getval(IMAGE_FILE, "GAIN"))
    magnitude_in = np.asarray(trials["magnitude_in"], dtype=float) + shift
    magnitude_out = np.asarray(trials["magnitude_out"], dtype=float) + shift
    recovered = np.asarray(trials["counts_recovered"], dtype=bool)

    # Input magnitude determines how many galaxies each trial represents.
    # For example, an injection at 20.5 mag represents about twice one at 20 mag.
    weights = 10 ** (INPUT_SLOPE * (magnitude_in - REFERENCE_MAG))

    # Output magnitude determines where that weight is counted. Use the full
    # injection table so objects can also scatter into the fit range.
    output_counts = recovered_counts(magnitude_out, weights, recovered, edges)
    output_slope = fit_slope(centres, output_counts, widths)

    # Integrate the ideal Euclidean curve across each bin to get its input count.
    edge_density = 10 ** (INPUT_SLOPE * (edges - REFERENCE_MAG))
    input_counts = np.diff(edge_density) / (INPUT_SLOPE * np.log(10))

    # Resample with replacement within each original group, keeping its size.
    # Include failed injections in the draws so recovery can vary across draws.
    rng = np.random.default_rng(SEED)
    bootstrap_slopes = []
    for _ in range(BOOTSTRAP_DRAWS):
        sample = np.concatenate([
            rng.integers(start, stop, size=stop - start)
            for start, stop in zip(group_edges[:-1], group_edges[1:])
        ])
        counts = recovered_counts(
            magnitude_out[sample], weights[sample], recovered[sample], edges
        )
        if np.all(counts > 0):
            bootstrap_slopes.append(fit_slope(centres, counts, widths))

    if len(bootstrap_slopes) < 2:
        raise ValueError("Too few bootstrap draws had positive counts in every fit bin.")

    slope_error = np.std(bootstrap_slopes, ddof=1)
    slope_change = output_slope - INPUT_SLOPE

    # Each relative column starts at 100 for easy visual comparison.
    bins = Table({
        "mag_lower": edges[:-1],
        "mag_upper": edges[1:],
        "mag_centre": centres,
        "euclidean_count_relative": 100 * input_counts / input_counts[0],
        "recovered_weight_sum": output_counts,
        "recovered_count_relative": 100 * output_counts / output_counts[0],
        "observed_count": fit["count"],
    })
    bins.write(HERE / "bin_counts.csv", format="ascii.csv", overwrite=True)
    plot_slope_comparison(
        centres, widths, input_counts, output_counts, fit, (fit_min, fit_max),
        output_slope, slope_error, observed.meta,
    )

    print(f"Fit range: {fit_min:g} to {fit_max:g} mag ({len(fit)} bins)")
    print(f"Injections: {len(trials)}")
    print(f"Assumed Euclidean slope: {INPUT_SLOPE:.3f}")
    print(f"Predicted recovered slope: {output_slope:.6f} +/- {slope_error:.6f}")
    print(f"Slope change (recovered minus input): {slope_change:+.6f}")
    print(f"Valid bootstrap draws: {len(bootstrap_slopes)}/{BOOTSTRAP_DRAWS}")
    print(f"Measured slope in the original image: {observed.meta['slope']:.6f}")
    print(f"Per-bin results: {HERE / 'bin_counts.csv'}")


if __name__ == "__main__":
    main()
