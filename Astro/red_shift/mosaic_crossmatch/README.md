# Redshift crossmatch for the Lockman Hole North mosaic

Run `python3 Astro/red_shift/mosaic_crossmatch/match_catalogues.py` from the project
root using NumPy, SciPy and Astropy. The inputs are the existing simple analysis
classification table, mosaic WCS and the cached public catalogue subsets.

- `redshifts_by_source.ecsv` has one row per source in the original
  `remaining_sample`, including unmatched sources. Spectroscopic and
  photometric estimates have separate columns.
- `redshift_matches.ecsv` preserves each survey measurement and positional
  separation. It includes positional matches for flagged star candidates so
  they can be inspected. Those rows are excluded from the per-source table.
- `coverage_by_magnitude.ecsv` counts unique source IDs in half-open bins of the
  original aperture magnitude. `radius_check.ecsv` compares match radii.
- `gaia_astrometry_check.ecsv` gives Gaia pair residuals before and after the final
  refit. The script prints the separate held-out statistics, computed before
  refitting on all Gaia candidates.

The FITS queries used the VizieR Harvard mirror and a cone of 13.2 arcmin
centred at ICRS (161.79156°, +59.26067°), with all columns and a 50,000-row limit.

| Cached input | Public catalogue |
|---|---|
| `lotss_lockman.fits` | [LoTSS Deep Fields DR1, J/A+A/648/A4/lockman](https://cdsarc.cds.unistra.fr/viz-bin/cat/J/A%2BA/648/A4) |
| `swire_full.fits` | [Revised SWIRE, II/326/zcatrev](https://cdsarc.cds.unistra.fr/viz-bin/cat/II/326) |
| `desi_dr1.fits` | [DESI DR1, V/161/zcatdr1](https://cdsarc.cds.unistra.fr/viz-bin/cat/V/161) |
| `gaia_dr3.fits` | [Gaia DR3, I/355/gaiadr3](https://cdsarc.cds.unistra.fr/viz-bin/cat/I/355) |
| `sdss_dr17.csv` | [SDSS DR17 SkyServer](https://skyserver.sdss.org/dr17/SearchTools/sql), `SpecObj`, RA 161.35–162.23°, Dec +59.04–+59.48° |

The script propagates Gaia reference positions to the mosaic observation date,
fits a quadratic correction to the celestial coordinates and pairs detections
with each catalogue using a 1 arcsec radius. A pair is accepted if each source
has just one candidate in the other list within that radius. This correction
is applied only to the derived coordinates. The original image and source
catalogue are unchanged.

DESI and SDSS matches have zero redshift warning and a galaxy or quasar label.
SWIRE and LoTSS spectroscopic values are literature compilations and can repeat
a measurement from another catalogue. If the preferred spectroscopic redshift
disagrees with another one, use the individual matches to review the source.
For reliable photometric subsamples, inspect the LoTSS primary redshift peak
bounds and the match fraction as a function of magnitude. Lack of a redshift
match is a separate selection effect from image detection completeness.
