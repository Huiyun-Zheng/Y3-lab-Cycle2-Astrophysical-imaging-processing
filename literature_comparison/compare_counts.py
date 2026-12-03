"""Compare observed differential counts with Yasuda et al. (2001), Table 2."""
from pathlib import Path

import matplotlib
import numpy as np
from astropy.table import Table

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "circular_moffat_analysis" / "results" / "simple_analysis"

# Northern stripe, r*, Run 756. Published units are per square degree per 0.5 mag.
# The common interval starts at our fit limit and ends at the SDSS reliability limit.
LOWER = np.array([18.5, 19.0, 19.5, 20.0, 20.5])
YASUDA = np.array([197.4, 336.5, 538.4, 825.9, 1216.0])
WIDTH = 0.5


def compare():
    counts = Table.read(INPUT / "differential_number_counts.ecsv")
    sources = Table.read(INPUT / "classified_sources.ecsv")
    area = float(counts.meta["area_deg2"])
    rows = counts[(counts["magnitude_lower"] >= LOWER[0]) &
                  (counts["magnitude_upper"] <= LOWER[-1] + WIDTH)]
    if not (np.array_equal(rows["magnitude_lower"], LOWER) and
            np.array_equal(rows["magnitude_upper"], LOWER + WIDTH)):
        raise ValueError("Regenerate the observed counts with matching 0.5 mag bins.")

    result = rows[["magnitude_lower", "magnitude_upper", "magnitude_centre", "count",
                   "density_deg2_mag", "density_error_mc", "log_error_mc"]].copy()
    result["sdss_density_deg2_mag"] = YASUDA / WIDTH
    result["expected_in_field"] = YASUDA * area
    result["ratio"] = result["count"] / result["expected_in_field"]

    # Check exactly which objects contribute to our counts in each bin.
    selected = sources[sources["remaining_sample"]]
    unknown = []
    for lower, count in zip(LOWER, result["count"]):
        inside = (selected["magnitude"] >= lower) & (selected["magnitude"] < lower + WIDTH)
        if np.count_nonzero(inside) != count:
            raise ValueError("Catalogue and differential counts disagree.")
        unknown.append(np.count_nonzero(selected["source_class"][inside] == "unknown"))
    result["our_unknown_count"] = unknown
    return result


def run():
    data = compare()
    data.write(HERE / "comparison.csv", format="ascii.csv", overwrite=True)
    mag = np.asarray(data["magnitude_centre"])
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 6), gridspec_kw={"height_ratios": [2, 1]})
    for column, label, colour in [
        ("density_deg2_mag", "Our selected sources", "tab:blue"),
        ("sdss_density_deg2_mag", "Yasuda northern stripe", "tab:orange"),
    ]:
        log_density = np.log10(data[column])
        slope, intercept = np.polyfit(mag, log_density, 1)
        top.plot(mag, slope * mag + intercept, color=colour, linewidth=1)
        error = data["log_error_mc"] if column == "density_deg2_mag" else None
        top.errorbar(mag, log_density, yerr=error, fmt="o", color=colour,
                     capsize=3, label=f"{label} (slope {slope:.3f})")

    top.set_title("Observed differential counts in matched 0.5 mag bins")
    top.set_ylabel(r"$\log_{10}\left[\frac{d^2N}{dm\,d\Omega}"
                   r"\,/\,(\mathrm{deg}^{-2}\,\mathrm{mag}^{-1})\right]$")
    top.legend()
    top.grid(alpha=0.25)

    bottom.axhline(1, color="gray", linestyle="--")
    bottom.errorbar(mag, data["ratio"], fmt="o", capsize=3,
                    yerr=data["density_error_mc"] / data["sdss_density_deg2_mag"])
    bottom.set_ylim(bottom=0)
    bottom.set_ylabel(r"$n_{\mathrm{ours}}/n_{\mathrm{SDSS}}$")
    bottom.set_xlabel("Apparent magnitude (bin centre)")
    bottom.set_xticks(mag)
    bottom.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(HERE / "comparison.png", dpi=200)
    plt.close(fig)

    print(data[["count", "expected_in_field", "our_unknown_count"]])
    print("Total expected:", sum(data["expected_in_field"]))


if __name__ == "__main__":
    run()
