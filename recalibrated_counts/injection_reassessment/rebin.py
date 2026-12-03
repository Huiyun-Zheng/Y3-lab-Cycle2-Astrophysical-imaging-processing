from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
from astropy.table import Table
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "injection_recovery"))
from run_injection_recovery import summarise, PROFILES, RADII

def make_plots(summary, output):
    all_field = summary[summary["subset"] == "all"]
    colours = ("#4077B6", "#8e3043", "#e99636")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True, layout="constrained")
    for i, profile in enumerate(PROFILES):
        for j, r_eff in enumerate(RADII):
            ax = axes[i, j]
            cell = all_field[(all_field["profile"] == profile) & (all_field["r_eff_pix"] == r_eff)]
            for column, label, colour in zip(
                ("detected", "usable_recovered", "counts_recovered"),
                ("New detection", "Usable photometry", "Retained (original star selection)"), colours,
            ):
                p = np.asarray(cell[column + "_fraction"])
                errors = np.array([p - cell[column + "_lower"], cell[column + "_upper"] - p])
                # Different line styles keep both stages visible when they agree.
                is_counts = column == "counts_recovered"
                ax.errorbar(
                    cell["mag_mid"], p, yerr=np.maximum(errors, 0),
                    linestyle="--" if is_counts else "-", marker="s" if is_counts else "o",
                    markerfacecolor="none" if is_counts else colour,
                    linewidth=1.2 if is_counts else 2, ms=4, capsize=2,
                    color=colour, label=label,
                )
            ax.set_title(f"{profile.replace('_', ' ')}; $r_e={r_eff:g}$ px")
            ax.set_ylim(-0.03, 1.03)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("Recalibrated injected magnitude")
    fig.supylabel("Recovery Rate")
    fig.savefig(output / "completeness.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, layout="constrained")
    for i, profile in enumerate(PROFILES):
        for j, r_eff in enumerate(RADII):
            ax = axes[i, j]
            cell = all_field[(all_field["profile"] == profile) & (all_field["r_eff_pix"] == r_eff)]
            enough = np.asarray(cell["n_bias_measurements"]) >= 5
            for column, label, colour in [
                ("delta_mag_total", "Measured aperture minus injected total", "#1f22a4"),
                ("delta_mag_aperture", "Measured minus true aperture magnitude", "#da4242"),
            ]:
                median = np.where(enough, cell[column + "_median"], np.nan)
                lower = np.where(enough, cell[column + "_p16"], np.nan)
                upper = np.where(enough, cell[column + "_p84"], np.nan)
                ax.plot(cell["mag_mid"], median, "o-", ms=3, color=colour, label=label)
                ax.fill_between(cell["mag_mid"], lower, upper, color=colour, alpha=0.13)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"{profile.replace('_', ' ')}; $r_e={r_eff:g}$ px")
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Photometric bias: bins with at least five usable recoveries", fontsize=12)
    fig.supxlabel("Injected finite-template total magnitude")
    fig.supylabel("Magnitude difference; median and 16–84% spread of usable recoveries")
    fig.savefig(output / "photometry_bias.png", dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    records = Table.read(ROOT / "injection_recovery/results/recovery.ecsv")
    header = fits.getheader(ROOT / "Astro/Fits_Data/mosaic.fits")
    shift = 2.5 * np.log10(header["GAIN"])
    limits = (min(records["mag_low"]) + shift, max(records["mag_high"]) + shift)
    for column in ("magnitude_in", "magnitude_out"):
        records[column] += shift
    records["mag_low"] = np.floor(records["magnitude_in"] * 2) / 2
    records["mag_high"] = records["mag_low"] + 0.5
    summary = summarise(records)
    assert sum(summary["n_injected"][summary["subset"] == "all"]) == len(records)
    summary["full_bin"] = (summary["mag_low"] >= limits[0]) & (summary["mag_high"] <= limits[1])
    summary.write(OUT / "summary.csv", overwrite=True)
    make_plots(summary[summary["full_bin"]], OUT)
    print("Coverage:", limits, "Trials:", len(records))
    for low in np.arange(18.5, 23.5, 0.5):
        group = records[records["mag_low"] == low]
        print(low, len(group), *(round(np.mean(group[k]), 3) for k in
              ("detected", "usable_recovered", "counts_recovered")))
