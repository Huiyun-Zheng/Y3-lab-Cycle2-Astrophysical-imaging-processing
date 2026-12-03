"""Repeat the fixed-detector analysis with a rate-consistent zero point."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "circular_moffat_analysis"))
sys.path.insert(0, str(ROOT / "yasuda_galaxy_remeasurement"))
import photometry_analysis_simple as simple
import compare as morphology
import matplotlib.pyplot as plt


def compare_yasuda(table, area):
    reference = Table.read(ROOT / "literature_comparison/comparison.csv")
    edges = np.r_[reference["magnitude_lower"], reference["magnitude_upper"][-1]]
    x = reference["magnitude_centre"]
    expected = reference["sdss_density_deg2_mag"] * area * np.diff(edges)
    results = reference[["magnitude_lower", "magnitude_upper", "sdss_density_deg2_mag"]].copy()
    for name, keep, mag in [
        ("Simple aperture", table["old_selected"], table["aperture_mag"]),
        ("Galaxy Petrosian", table["morphology"] == "galaxy", table["petro_mag"]),
    ]:
        counts = np.histogram(mag[keep & np.isfinite(mag) & (mag < edges[-1])], edges)[0]
        results[name.replace(" ", "_")] = counts
    results["expected_yasuda"] = expected
    results.write(OUT / "yasuda.csv", overwrite=True)
    data = Table.read(OUT / "differential_number_counts.ecsv")
    data = data[(data["magnitude_lower"] >= edges[0]) & (data["magnitude_upper"] <= edges[-1])]
    np.testing.assert_array_equal(data["magnitude_centre"], x)
    np.testing.assert_array_equal(data["count"], results["Simple_aperture"])
    data["sdss_density_deg2_mag"] = reference["sdss_density_deg2_mag"]
    data["ratio"] = data["count"] / expected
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
    fig.savefig(OUT / "yasuda.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    # Only the private temporary copy carries the converted header.
    with TemporaryDirectory(dir=OUT) as tmp:
        mosaic = Path(tmp) / "mosaic.fits"
        with fits.open(simple.FITS_PATH) as hd:
            hdr = hd[0].header
            hdr["MAGZPT"] += 2.5 * np.log10(hdr["GAIN"])
            hd.writeto(mosaic)
        simple.FITS_PATH = mosaic
        simple.OUTPUT_DIR = OUT
        cat, _ = simple.run_analysis(simple.MEASUREMENT_MAG_LIMIT, simple.CLASSIFICATION_MAG_LIMIT,
                                     (18.5, 22), None)
        simple.add_slope_error_and_differential_counts(cat, OUT, fits.getheader(mosaic))
        morphology.CAT = OUT / "classified_sources.ecsv"
        morphology.OUT = OUT
        morphology.MOSAIC = mosaic
        morphology.compare = compare_yasuda
        morphology.run()
