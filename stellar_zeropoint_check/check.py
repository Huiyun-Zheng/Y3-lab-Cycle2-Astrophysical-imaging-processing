"""Calibrate the mosaic from field stars without changing its header or catalogues."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.table import Table, join
from astropy.time import Time
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
CROSS = ROOT / "Astro/red_shift/mosaic_crossmatch"
DETECT = ROOT / "source_detection_neighbour_refined/results"
RADII = (5, 8, 12, 16)
COEFF = [-0.09837, 0.08592, 0.1907, -0.1701, 0.02263]


def measure():
    image, header = fits.getdata(ROOT / "Astro/Fits_Data/mosaic.fits", header=True)
    gain, time = header["GAIN"], header["EXPTIME"]
    cat = Table.read(DETECT / "sources.ecsv")
    tree = cKDTree(np.column_stack((cat["x"], cat["y"])))
    gaia = Table.read(CROSS / "gaia_dr3.fits")
    gaia.rename_column("Source", "gaia_source_id")
    stars = join(Table.read(CROSS / "gaia_astrometry_check.ecsv"), gaia, keys="gaia_source_id")
    stars.rename_column("source_id", "id")
    stars = join(stars, cat, keys="id")
    # Compare an independent r measurement with Gaia's colour-based reference.
    coords = SkyCoord(ra=stars["RA_ICRS"], dec=stars["DE_ICRS"],
                      pm_ra_cosdec=stars["pmRA"], pm_dec=stars["pmDE"],
                      obstime=Time(2016.0, format="jyear")).apply_space_motion(new_obstime=Time(header["DATE-OBS"]))
    swire = Table.read(CROSS / "swire_full.fits")
    i, j, sep, _ = search_around_sky(SkyCoord(coords.ra, coords.dec),
                                      SkyCoord(swire["RAJ2000"], swire["DEJ2000"]), 1 * u.arcsec)
    unique = (np.bincount(i)[i] == 1) & (np.bincount(j)[j] == 1)
    sdss = {a: float(swire["rmag2"][b]) for a, b in zip(i[unique], j[unique])
            if 0 < swire["e_rmag2"][b] < 0.08 and 15 < swire["rmag2"][b] < 23}
    ps = Table.read(OUT / "panstarrs.csv")
    ps_sky = SkyCoord(ps["raMean"], ps["decMean"], unit="deg")
    near_ps_epoch = coords.apply_space_motion(new_obstime=Time(2013.0, format="jyear"))
    i, j, sep, _ = search_around_sky(SkyCoord(near_ps_epoch.ra, near_ps_epoch.dec), ps_sky, 1 * u.arcsec)
    unique = (np.bincount(i)[i] == 1) & (np.bincount(j)[j] == 1)
    ps_match = {a: (ps["rMeanPSFMag"][b], dist.arcsec) for a, b, dist in zip(i[unique], j[unique], sep[unique])
                if ps["rMeanPSFMagNpt"][b] >= 3 and 0 < ps["rMeanPSFMagErr"][b] < 0.05}
    rows = []
    with fits.open(DETECT / "detection_products.fits") as hd:
        mask, labels, bg = [hd[k].data for k in ("DETMASK", "SOURCES", "BACKGROUND")]
        for idx, s in enumerate(stars):
            x, y = s["x"], s["y"]
            if min(x, y, image.shape[1] - 1 - x, image.shape[0] - 1 - y) < 32:
                continue
            ys = slice(round(y) - 31, round(y) + 32)
            xs = slice(round(x) - 31, round(x) + 32)
            yy, xx = np.mgrid[ys, xs]
            radius = np.hypot(xx - x, yy - y)
            data = image[ys, xs].astype(float)
            residual = data - bg[ys, xs]
            seg = labels[ys, xs]
            good = (mask[ys, xs] == 0) & np.isfinite(residual)
            clean = good & ((seg == 0) | (seg == s["segment_id"]))
            ring = (radius >= 22) & (radius < 30)
            sky = ring & good & (seg == 0)
            if sky.sum() < 0.6 * ring.sum():
                continue
            _, local, _ = sigma_clipped_stats(residual[sky])
            flux = [np.sum((residual - local)[radius < r]) for r in RADII]
            peak = data[radius < 5].max()
            distance = tree.query([x, y], k=2)[0][1]
            colour = float(s["BP-RP"])
            ref = s["Gmag"] - np.polynomial.polynomial.polyval(colour, COEFF)
            if not (s["usable"] and s["corrected_arcsec"] <= 0.5 and distance > 20
                    and peak < 0.8 * header["SATURATE"] and clean[radius < 16].all()
                    and s["elongation"] < 1.4 and s["aperture_snr"] >= 30
                    and s["RUWE"] < 1.4 and 0.3 < colour < 2.0 and ref > 15
                    and max(s["e_BPmag"], s["e_RPmag"]) < 0.05
                    and s["VarFlag"] != "VARIABLE" and np.min(flux) > 0):
                continue
            zp = ref + 2.5 * np.log10(np.array(flux) * gain / time)
            rows.append((s["id"], s["gaia_source_id"], x, y, peak, distance, s["corrected_arcsec"],
                         colour, ref, sdss.get(idx, np.nan), *ps_match.get(idx, (np.nan, np.nan)), local, *flux, *zp))
    names = ["id", "gaia_id", "x", "y", "peak_adu", "nearest_pix", "match_arcsec",
             "bp_rp", "gaia_predicted_r", "swire_sdss_r", "ps1_r", "ps1_sep_arcsec", "sky_residual_adu"]
    table = Table(rows=rows, names=names + [f"flux_{r}" for r in RADII] + [f"zp_{r}" for r in RADII])
    table.write(OUT / "calibration_stars.ecsv", overwrite=True)
    return table, header


def report(t, h):
    z = np.asarray(t["zp_12"])
    median = np.median(z)
    rng = np.random.default_rng(17)
    ci = np.percentile(np.median(rng.choice(z, (5000, len(z))), axis=1), [16, 84])
    lines = [f"N={len(z)}. Electron/s ZP median {median:.4f}; bootstrap median 16/84% {ci}; "
             f"stellar scatter (1.4826 MAD) {1.4826 * np.median(abs(z - median)):.4f}.",
             f"ADU/s equivalent {median - 2.5 * np.log10(h['GAIN']):.4f}."]
    for r in RADII:
        lines.append(f"Radius {r} pix: median zero point {np.median(t[f'zp_{r}']):.4f}")
    independent = np.isfinite(t["swire_sdss_r"])
    other = z + t["swire_sdss_r"] - t["gaia_predicted_r"]
    ps_ok = np.isfinite(t["ps1_r"])
    ps_zp = z + t["ps1_r"] - t["gaia_predicted_r"]
    for label, keep, val in [
        ("PS1 direct r", ps_ok, ps_zp),
        ("Gaia on PS1 subset", ps_ok, z),
        ("SWIRE SDSS r (direct)", independent, other),
        ("Gaia on same SDSS subset", independent, z),
        ("Gaia separation < 0.25 arcsec", t["match_arcsec"] < .25, z),
        ("Peak < 18000 ADU", t["peak_adu"] < 18000, z),
        ("Neighbour > 30 pixels", t["nearest_pix"] > 30, z),
        ("Bluer half", t["bp_rp"] <= np.median(t["bp_rp"]), z),
        ("Redder half", t["bp_rp"] > np.median(t["bp_rp"]), z),
    ]:
        if np.any(keep):
            lines.append(f"{label}: N={sum(keep)}, median {np.median(val[keep]):.4f}")
    cat = Table.read(ROOT / "yasuda_galaxy_remeasurement/sources.ecsv")
    mag = cat["petro_mag"][cat["morphology"] == "galaxy"]
    comp = Table.read(ROOT / "yasuda_galaxy_remeasurement/comparison.csv")
    edges = np.arange(18.5, 21.01, 0.5)
    for label, shift in [("Original", 0), ("Gain conversion", 2.5 * np.log10(h["GAIN"])),
                         ("Stellar calibration", median - h["MAGZPT"])]:
        shifted = mag + shift
        counts = np.histogram(shifted[np.isfinite(shifted) & (shifted < edges[-1])], bins=edges)[0]
        lines.append(f"{label}: shift {shift:+.4f}, counts {counts.tolist()}, "
                     f"total {counts.sum()}, ratio {counts.sum() / sum(comp['expected_in_field']):.3f}")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax = axes[0]
    ax.scatter(t["gaia_predicted_r"], z, label="Gaia colour estimate", s=23)
    ax.scatter(t["ps1_r"][ps_ok], ps_zp[ps_ok], facecolors="none",
               edgecolors="tab:orange", label="Pan-STARRS direct r", s=42)
    ax.axhline(h["MAGZPT"], ls=":", color="gray", label="Header value")
    ax.axhline(h["MAGZPT"] + 2.5 * np.log10(h["GAIN"]), ls="--", color="black", label="Header + gain conversion")
    ax.set(xlabel="Reference r magnitude", ylabel="Zero point for electrons per second")
    ax.legend(fontsize=8)
    for row in t:
        axes[1].plot(RADII, [row[f"zp_{r}"] - row["zp_12"] for r in RADII], alpha=.17, color="gray")
    axes[1].plot(RADII, [np.median(t[f"zp_{r}"] - z) for r in RADII], "o-", label="Median")
    axes[1].set(xlabel="Aperture radius (pixels)", ylabel="Zero point relative to 12 pixels (mag)")
    axes[1].legend()
    fig.savefig(OUT / "stellar_check.png", dpi=180)


if __name__ == "__main__":
    report(*measure())
