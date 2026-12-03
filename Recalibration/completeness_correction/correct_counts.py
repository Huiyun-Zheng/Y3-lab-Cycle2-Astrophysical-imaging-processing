"""Estimate total-magnitude counts from aperture counts with the saved injections."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHOTO = ROOT / "circular_moffat_analysis"
DATA = PHOTO / "results" / "simple_analysis"
sys.path.insert(0, str(PHOTO))
sys.path.insert(0, str(ROOT))
from calibration import electron_rate_header
from photometry_analysis_simple import differential_count_errors

# Approximate input counts per magnitude by a power law with equal morphology weights.
PRIOR_SLOPE = 0.4
DRAWS = 2000


def correction(trials, edges, shift, slope, sample):
    mag_in = trials["magnitude_in"][sample] + shift
    mag_out = trials["magnitude_out"][sample] + shift
    retained = trials["counts_recovered"][sample]
    weights = 10 ** (slope * (mag_in - 20))
    # Sum all inputs at true magnitude, but only retained outputs at aperture
    # magnitude. Sources may enter from either side of the fitted interval.
    ideal = np.histogram(mag_in, edges, weights=weights)[0]
    recovered = np.histogram(mag_out[retained], edges, weights=weights[retained])[0]
    if np.any(recovered <= 0):
        raise ValueError("An output bin has no recovered weight.")
    return ideal / recovered


def plot_counts(name, x, raw, corrected, bootstrap, joint, norm, fit):
    mask = (x >= fit[0]) & (x <= fit[1])
    def slopes(samples):
        selected = samples[:, mask]
        valid = np.all(selected > 0, axis=1)
        return np.polyfit(x[mask], np.log10(selected[valid]).T, 1)[0]

    y = np.log10(corrected / norm)
    line = np.polyfit(x[mask], y[mask], 1)
    total = np.std(slopes(joint), ddof=1)
    injection = np.std(slopes(bootstrap), ddof=1)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.axvspan(*fit, color="grey", alpha=0.10)
    ax.plot(x, np.log10(raw / norm), "o--", color="grey", label="Observed aperture counts")
    # First-order errors on log density, as in the observed counts figures.
    for samples, color, cap, label in [
        (joint, "royalblue", 5, "Corrected counts, combined error"),
        (bootstrap, "darkorange", 2, "Injection sampling error only"),
    ]:
        err = samples.std(axis=0, ddof=1) / (np.log(10) * corrected)
        ax.errorbar(x, y, yerr=err, fmt="o" if cap == 5 else "none",
                    color=color, capsize=cap, label=label)
    ax.plot(fit, np.polyval(line, fit), color="crimson",
            label=f"Corrected slope = {line[0]:.3f} ± {total:.3f}")
    unit = "deg⁻² mag⁻¹" if name == "differential" else "deg⁻²"
    ax.set(xlabel="r magnitude (bin centre)" if name == "differential" else "Limiting r magnitude",
           ylabel=f"log₁₀ surface density [{unit}]", title=f"Completeness-corrected {name} counts")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(HERE / f"{name}_counts.png", dpi=300)
    plt.close(fig)
    print(name, "slope, combined SD, injection SD:", line[0], total, injection)


def main():
    obs = Table.read(DATA / "differential_number_counts.ecsv")
    fit = np.asarray(obs.meta["fit_range"])
    area = obs.meta["area_deg2"]
    header = fits.getheader(ROOT.parent / "Astro/Fits_Data/mosaic.fits")
    shift = 2.5 * np.log10(header["GAIN"])
    trials = Table.read(ROOT / "injection_reassessment/original_recovery.ecsv")
    trials = trials.group_by(["profile", "r_eff_pix", "mag_low"])
    groups = np.split(np.arange(len(trials)), trials.groups.indices[1:-1])
    assert len(set(map(len, groups))) == 1
    # Start at the first fully simulated bin. Stop at the faint fit boundary.
    bins = obs[(obs["magnitude_lower"] >= min(trials["mag_low"]) + shift)
               & (obs["magnitude_upper"] <= fit[1])]
    edges = np.r_[bins["magnitude_lower"], bins["magnitude_upper"][-1]]
    widths = np.diff(edges)
    centre = np.asarray(bins["magnitude_centre"])
    assert np.allclose(widths, 0.5) and edges[0] <= fit[0] and edges[-1] == fit[1]
    indices = np.arange(len(trials))
    factor = correction(trials, edges, shift, PRIOR_SLOPE, indices)

    # Resample whole trial rows within each original profile, size and input bin.
    rng = np.random.default_rng(20261203)
    group_indices = np.stack(groups)
    factors = []
    for _ in range(DRAWS):
        draws = rng.integers(group_indices.shape[1], size=group_indices.shape)
        sample = np.take_along_axis(group_indices, draws, axis=1).ravel()
        factors.append(correction(trials, edges, shift, PRIOR_SLOPE, sample))
    factors = np.asarray(factors)

    cat = Table.read(DATA / "classified_sources.ecsv")
    cat = cat[cat["remaining_sample"]]
    raw = np.asarray(bins["count"])
    bright = sum(cat["magnitude"] < edges[0])
    # Include the observed bright tail in N(<m); its completeness is unmeasured.
    full_edges = np.r_[-np.inf, edges]
    counts = np.histogram(cat["magnitude"], full_edges)[0]
    np.testing.assert_array_equal(counts, np.r_[bright, raw])
    _, _, mc = differential_count_errors(cat["aperture_flux_adu"], cat["flux_error_adu"],
                                         electron_rate_header(header), full_edges, DRAWS, True)
    corrected = raw * factor
    inj = raw * factors
    joint = mc[:, 1:] * factors
    plot_counts("differential", centre, raw, corrected, inj, joint, area * widths, fit)
    plot_counts("cumulative", edges[1:], bright + raw.cumsum(), bright + corrected.cumsum(),
                bright + inj.cumsum(axis=1), mc[:, :1] + joint.cumsum(axis=1), area, fit)
    Table({"mag_lower": edges[:-1], "mag_upper": edges[1:], "observed": raw,
           "correction_factor": factor, "factor_bootstrap_sd": factors.std(axis=0, ddof=1),
           "corrected": corrected, "count_injection_sd": inj.std(axis=0, ddof=1),
           "count_combined_sd": joint.std(axis=0, ddof=1)}).write(
               HERE / "corrected_bins.csv", format="ascii.csv", overwrite=True)
    print("Uncorrected sources brighter than first edge:", bright)
    for slope in (0.3, 0.5):
        values = raw * correction(trials, edges, shift, slope, indices)
        keep = centre >= fit[0]
        print("Prior sensitivity:", slope, np.polyfit(centre[keep], np.log10(values[keep]), 1)[0])


if __name__ == "__main__":
    main()
