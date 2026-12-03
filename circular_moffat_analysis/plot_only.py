from pathlib import Path

from astropy.table import Table
import matplotlib.pyplot as plt
import numpy as np

folder = Path("circular_moffat_analysis/results/simple_analysis")
counts = Table.read(folder / "differential_number_counts.ecsv")
meta = counts.meta

x = np.asarray(counts["magnitude_centre"])
y = np.asarray(counts["log10_density"])
error = np.asarray(counts["log_error_mc"])
valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(error)

lo, hi = meta["fit_range"]
fit_x = np.linspace(lo, hi, 200)
slope = meta["slope"]
fit_y = slope * fit_x + meta["intercept"]

fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")

ax.axvspan(lo, hi, color="grey", alpha=0.10)
ax.errorbar(
    x[valid], y[valid], yerr=error[valid],
    fmt="o-", color="royalblue", capsize=2,
    label="Observed counts (MC errors)",
)
ax.plot(
    fit_x, fit_y, color="red",
    label=f"Slope = {slope:.3f} ± {meta['slope_error']:.3f}",
)
ax.set_xlabel("Aperture magnitude, r")
ax.set_ylabel(r"$\log_{10}[(n)/(1\,\mathrm{deg}^{-2}\,\mathrm{mag}^{-1})]$")
ax.set_title("Observed differential counts")
ax.grid(alpha=0.25)
ax.legend()
fig.savefig(folder / "differential_counts_replot.png", dpi=300)
plt.close(fig)