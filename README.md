<p align="center">
  <a href="https://github.com/skyborn-org/Skyborn" target="_blank">
    <img src="https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/_static/SkyBornLogo.svg" alt="Skyborn Logo" width="400"/>
  </a>
</p>

[![PyPI version](https://badge.fury.io/py/skyborn.svg)](https://badge.fury.io/py/skyborn)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/skyborn)](https://pypi.org/project/skyborn/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/skyborn)](https://pypi.org/project/skyborn/)
[![License](https://img.shields.io/github/license/skyborn-org/Skyborn)](https://github.com/skyborn-org/Skyborn/blob/main/LICENSE)
[![Tests](https://github.com/skyborn-org/Skyborn/actions/workflows/stable-ci.yml/badge.svg)](https://github.com/skyborn-org/Skyborn/actions/workflows/stable-ci.yml)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-1D4E89)](https://github.com/skyborn-org/Skyborn)
[![Code style](https://img.shields.io/badge/code%20style-black-blue.svg)](https://github.com/psf/black)
[![Build Status](https://github.com/skyborn-org/Skyborn/actions/workflows/test-coverage.yml/badge.svg?branch=main)](https://github.com/skyborn-org/Skyborn/actions/workflows/test-coverage.yml?query=branch%3Amain)
[![Documentation](https://img.shields.io/badge/docs-Read%20the%20Docs-1B9E77)](https://skyborn.readthedocs.io/en/latest/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18075252.svg)](https://doi.org/10.5281/zenodo.18075252)

## Architecture & Platform Support

**Skyborn** is a pure-Python orchestration toolkit (`py3-none-any` wheel, built with `hatchling`) powered by self-contained **Pure-Rust** compiled backend packages:

| Package | Latest | Role | Key Capabilities |
| :--- | :---: | :--- | :--- |
| **[`skyborn-backend`](https://github.com/skyborn-org/skyborn-backend)** | [![PyPI](https://img.shields.io/pypi/v/skyborn-backend)](https://pypi.org/project/skyborn-backend/) | Computational kernels (`_backend_rs`, PyO3 + Rayon) | Mann-Kendall &amp; Theil-Sen batch, GPI / CAPE / DCAPE / SRH, Poisson &amp; `SphericalPlan` gridfill, hybrid-to-pressure &amp; bilinear/conservative regridding, Eady growth rate, Lanczos filter, Liang/Granger causality |
| **[`skyborn-spharm`](https://github.com/skyborn-org/skyborn-spharm)** | [![PyPI](https://img.shields.io/pypi/v/skyborn-spharm)](https://pypi.org/project/skyborn-spharm/) | Spherical harmonic transforms (`_spharm_rs`, `faer` + `rustfft`) | Zero-copy C-order &amp; South-to-North (`S2N`) transforms, native `float32`/`float64`, ultra-high-res `F480` (`960×1920`), packed reduced Gaussian grids (`O80`–`O1280`), drop-in `pyspharm` &amp; `VectorWind` compatibility |
| **[`skyborn-plot`](https://github.com/skyborn-org/skyborn-plot)** | [![PyPI](https://img.shields.io/pypi/v/skyborn-plot)](https://pypi.org/project/skyborn-plot/) | Vector &amp; contour plotting (`_plot_rs`) | NCL-style `curly_vector` integration (`color_along_curve`, `avoid_overlap`, `cyclic`/`polar`), isotropic &amp; global `pattern` stippling (`"hex"`, `"ncl"`, `"poisson"`), swept &amp; open contour arrow heads, `ref_length_px` cross-panel key scaling |
| **[`skyborn-cdo`](https://github.com/skyborn-org/Skyborn-cdo)** *(optional `[cdo]`)* | [![PyPI](https://img.shields.io/pypi/v/skyborn-cdo)](https://pypi.org/project/skyborn-cdo/) | Bundled CDO CLI wrapper | Pre-compiled Climate Data Operators (`cdo`) binary &amp; shared libraries |

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/Skyborn/main/assets/skyborn_architecture.svg" alt="Skyborn Pure-Python and Pure-Rust Ecosystem Architecture" width="880"/>
</p>

- **Cross-Platform First-Class Support**: Linux (`manylinux_2_28` `x86_64` / `aarch64`), macOS (`arm64` / `x86_64`), and Windows (`win_amd64`), across **Python 3.10+**.
- **Zero Compiler or Fortran Runtime Dependencies**: Installing `skyborn` requires no `gfortran`, `libgfortran`, `Cython`, or `Meson` toolchain.

## Installation

Install `skyborn` and its Pure-Rust backends via `pip` (lightweight core install with 7 runtime dependencies):

```bash
pip install skyborn
```

Install optional feature extras only when needed, or install all optional analytical extras together:

```bash
pip install "skyborn[meteo]"      # MetPy support (calculate_theta_se, absolute_vorticity_850, Pint unit conversion)
pip install "skyborn[causality]"  # statsmodels support (granger_causality, ar1_fit_evenly, sm_ar1_sim)
pip install "skyborn[dask]"       # Dask-chunked mann_kendall_xarray and triple_to_grid
pip install "skyborn[regrid]"     # scikit-learn BallTree nearest-neighbor regridding
pip install "skyborn[all]"        # All optional analytical extras (meteo, causality, dask, regrid)
```

To also install the optional bundled CDO binary (`skyborn-cdo`, supported on Linux `x86_64`, macOS `arm64`, and Windows `AMD64`):

```bash
pip install "skyborn[cdo]"
```

For GRIB support (`cfgrib` + `eccodes`):

```bash
pip install "skyborn[grib]"
```

## Documentation

**Full documentation is available at: [Documentation](https://skyborn.readthedocs.io/en/latest/)**

## Quick Start (Offline Synthetic Data)

Run Skyborn diagnostics immediately after `pip install skyborn` with zero external NetCDF files or network access using `skyborn.datasets`:

```python
import skyborn
from skyborn.calc.mann_kendall import mann_kendall_xarray
from skyborn.gridfill.xarray import gridfill
from skyborn.windspharm.xarray import VectorWind

# 1. Global wind diagnostics (streamfunction & velocity potential)
wind_ds = skyborn.datasets.example_wind()
sf, vp = VectorWind(wind_ds["u"], wind_ds["v"]).sfvp()

# 2. Spherical gap filling on masked fields
masked_ds = skyborn.datasets.example_masked_field()
temp_filled = gridfill(masked_ds["temperature"])

# 3. Multidimensional Mann-Kendall trends on monthly gridded time series
series_ds = skyborn.datasets.example_monthly_series()
trends = mann_kendall_xarray(series_ds["precip"], dim="time", test="hamed_rao")
```

Switching from NCL, MetPy, GeoCAT, `windspharm`, or `pymannkendall`? See the side-by-side [Migration Guide](https://skyborn-org.github.io/Skyborn/migration.html).

## Key Features & Submodules

### Spatial Trend Analysis & Climate Index Regression

Skyborn provides high-throughput spatial trend calculation, multidimensional Mann-Kendall testing, and climate index regression analysis for atmospheric datasets:

![Precipitation Trends Comparison](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/precipitation_trends_comparison_1979_2014.png)

**Key Capabilities:**
- **Multidimensional Mann-Kendall & Theil-Sen Batch Kernels**: Supports original, Yue-Wang, Hamed-Rao, seasonal, correlated seasonal, grouped multivariate, regional, correlated multivariate, and partial Mann-Kendall workflows across `(time, lat, lon)` and `(time, level, lat, lon)` NumPy, xarray, and Dask arrays.
- **Linear Trend & Climate Index Regression**: Vectorized slope, correlation, and significance testing with NINO 3.4, PDO, NAO, and AMO indices.

### Skyborn Windspharm & Spharm Submodules

`skyborn.spharm` and `skyborn.windspharm` delegate directly to `skyborn-spharm` (`_spharm_rs`), delivering zero-copy C-order and `S2N` transforms for global rotational/divergent wind diagnostics (**streamfunction**, **velocity potential**, vorticity, divergence, Rossby wave source):

![Streamfunction and Velocity Potential](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/windspharm_sfvp_analysis.png)

### Skyborn Gridfill Submodule

`skyborn.gridfill` is the primary gap-filling namespace in Skyborn, providing spherical scalar/vector PDE and spectral gap filling (`gridfill`, `gridfill_vector`, `GridFillPlan`, `GridFillInfo`), low-level Rust backend plan classes (`SphericalPlan`, `ReducedPlan`), legacy planar Poisson relaxation (`fill`), and coordinate-aware `skyborn.gridfill.xarray` helpers for gridded atmospheric and oceanic datasets:

![Gridfill Missing Data Interpolation](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/gridfill_demo_result_readme.png)

### Curly Vector Plotting

`skyborn.plot.curly_vector` provides an NCL-like curved-vector renderer for Matplotlib and Cartopy axes across regular lat-lon, curvilinear (WRF), and vertical latitude-pressure cross-sections:

![Curly Vector WRF Example](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/wrf_curly_vector_integration_direction_density08_ref10.png)

![Curly Vector Vertical Profile Example](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/hadley_msf_v_omega_ncl_curly.png)

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import skyborn
from skyborn.plot import curly_vector

ds = skyborn.datasets.example_wind()

fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.Robinson(central_longitude=180))
ax.set_global()

curly_vector(
    ds,
    x="longitude",
    y="latitude",
    u="u",
    v="v",
    ax=ax,
    transform=ccrs.PlateCarree(),
    density=0.9,
    color="black",
    arrowstyle="->",
    linewidth=1.2,
    arrowsize=1.2,
    zorder=3,
    integration_direction="both",
    ref_magnitude=30.0,
    ref_length=0.1,
)
ax.coastlines()
```

## Pure-Rust Performance Highlights

*Measured on Apple M5 (`arm64`, 10 CPU, 32 GB RAM) comparing Pure-Rust releases against legacy Fortran/C/Cython and external Python libraries (`pymannkendall`, `tcpyPI`):*

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/Skyborn/main/assets/skyborn_benchmarks.svg" alt="Skyborn Pure-Rust Ecosystem Performance Benchmarks" width="880"/>
</p>

- **Climate Trend & Causality (`skyborn-backend`)**: Up to **633.3×** faster Mann–Kendall Hamed–Rao and **566.9×** faster Original MK than `pymannkendall` with exact `tau`/`z` parity (`0.0` diff), plus **28.98×** faster Hamed–Rao batches, **25.46×** faster conservative regridding, **10.37×** faster isentropic & **9.26×** faster hybrid-pressure interpolation, and **3.40×** faster Poisson `gridfill` than legacy Cython/Fortran.
- **Tropical Cyclone Intensity & Thermo (`skyborn-backend`)**: **49.39×** faster `CAPE`, **41.66×** faster `DCAPE`, and **28.80×** faster gridded GPI than `tcpyPI` (`1.30 ms` vs `37.44 ms` on `2,048` profiles, `5.5e−4 m/s` max `vmax` diff), sustaining **1,570,127 profiles/s** on global `2.5°` grids.
- **Spherical Harmonics & Plotting (`skyborn-spharm` / `skyborn-plot`)**: Sub-millisecond to few-millisecond `S2N` C-order transforms supporting `F480` (`960×1920`) and `O80`–`O1280` reduced Gaussian grids, paired with up to **24.80×** faster contour/curly-vector geometry kernels.

## Citation

If you use Skyborn in your research, please cite it using the following format:

```bibtex
@software{su2025skyborn,
  author = {Su, Qianye},
  title = {Skyborn: Climate Data Analysis Toolkit},
  year = {2025},
  doi = {10.5281/zenodo.18075252},
  url = {https://doi.org/10.5281/zenodo.18075252}
}
```

Or in text:
> Su, Q. (2025). Skyborn: Climate Data Analysis Toolkit. Zenodo. https://doi.org/10.5281/zenodo.18075252
