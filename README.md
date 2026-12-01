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

**Skyborn v0.5.0** is a pure-Python orchestration toolkit (`py3-none-any` wheel, built with `hatchling`) powered by three self-contained **Pure-Rust** compiled backend packages:

| Package | Role | Key Capabilities |
| :--- | :--- | :--- |
| **[`skyborn-backend`](https://github.com/skyborn-org/skyborn-backend)** (`>=0.2.1`) | Computational kernels (`_backend_rs`, PyO3 + Rayon) | Mann-Kendall v2 & Theil-Sen batch, GPI / CAPE / DCAPE / SRH, Poisson & `SphericalPlan` gridfill, hybrid-to-pressure & bilinear/conservative regridding, Eady growth rate, Lanczos filter, Liang/Granger causality |
| **[`skyborn-spharm`](https://github.com/skyborn-org/skyborn-spharm)** (`>=0.2.0`) | Spherical harmonic transforms (`_spharm_rs`, `faer` + `rustfft`) | Zero-copy C-order & South-to-North (`S2N`) transforms, native `float32`/`float64`, ultra-high-res `F480` (`960×1920`), packed reduced Gaussian grids (`O80`–`O1280`), drop-in `pyspharm` & `VectorWind` compatibility |
| **[`skyborn-plot`](https://github.com/skyborn-org/skyborn-plot)** (`>=0.2.0`) | Vector & contour plotting (`_plot_rs`) | NCL-style `curly_vector` integration, batched glyph tracing & candidate thinning, swept & open contour arrow heads, `ref_length_px` cross-panel key scaling |
| **[`skyborn-cdo`](https://github.com/skyborn-org/Skyborn-cdo)** (`>=2.6.0.3`, optional `[cdo]`) | Bundled CDO CLI wrapper | Pre-compiled Climate Data Operators (`cdo`) binary & shared libraries for Linux `x86_64`, macOS `arm64`, and Windows `x86_64` |

<p align="center">
  <img src="assets/skyborn_architecture.svg" alt="Skyborn v0.5.0 Pure-Python and Pure-Rust Ecosystem Architecture" width="880"/>
</p>

- **Cross-Platform First-Class Support**: Linux (`manylinux2014` `x86_64` / `aarch64`), macOS (`arm64` / `x86_64`), and Windows (`win_amd64`), across **Python 3.9–3.15**.
- **Zero Compiler or Fortran Runtime Dependencies**: Installing `skyborn` requires no `gfortran`, `libgfortran`, `Cython`, or `Meson` toolchain.

## Installation

Install `skyborn` and its Pure-Rust backends via `pip`:

```bash
pip install skyborn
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

`skyborn.gridfill` provides physically consistent Poisson and spectral spherical-harmonic (`SphericalPlan`) gap filling for gridded atmospheric and oceanic datasets:

![Gridfill Missing Data Interpolation](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/gridfill_demo_result_readme.png)

### Curly Vector Plotting

`skyborn.plot.curly_vector` provides an NCL-like curved-vector renderer for Matplotlib and Cartopy axes across regular lat-lon, curvilinear (WRF), and vertical latitude-pressure cross-sections:

![Curly Vector WRF Example](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/wrf_curly_vector_integration_direction_density08_ref10.png)

![Curly Vector Vertical Profile Example](https://raw.githubusercontent.com/skyborn-org/Skyborn/main/docs/source/images/hadley_msf_v_omega_ncl_curly.png)

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from skyborn.plot import curly_vector

fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.Robinson(central_longitude=180))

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
ax.set_global()
```

## Pure-Rust Performance Benchmarks

All timings below are observed median wall times measured against live PyPI releases (`skyborn-backend==0.2.1`, `skyborn-plot==0.2.0`, `skyborn-spharm==0.2.0`, `pymannkendall==1.4.3`, `tcpyPI==1.5.0`) on Apple M5 (`arm64`, 10 CPU, 32 GB RAM, Python 3.13.18; `0.1.0` baselines on Python 3.12.16, `numpy==2.5.5`):

<p align="center">
  <img src="assets/skyborn_benchmarks.svg" alt="Skyborn Pure-Rust Ecosystem Performance Benchmarks" width="880"/>
</p>

### 1. `skyborn-backend==0.2.1` vs. External Python Libraries

| Benchmark | Shape / Size | `skyborn-backend 0.2.1` | Reference Library | Speedup | Numerical Agreement |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Mann-Kendall Hamed-Rao | `(60, 500)` | **0.63 ms** | `400.96 ms` (`pymannkendall 1.4.3`) | **633.3×** | `tau` max diff `0.0`, slope `6.94e-18` |
| Mann-Kendall Original | `(60, 2000)` | **2.59 ms** | `1465.47 ms` (`pymannkendall 1.4.3`) | **566.9×** | `z`/`tau` max diff `0.0`, slope `1.39e-17` |
| GPI Gridded | `(8, 32, 64)` | **3.18 ms** | `37.45 ms` (`tcpyPI 1.5.0` loop) | **11.76×** | `vmax` max diff `0.365 m/s` (f32 vs f64 constants) |
| GPI Single Profile | `(8,)` | **0.0083 ms** | `0.0194 ms` (`tcpyPI 1.5.0`) | **2.32×** | `vmax` abs diff `0.051 m/s` |
| GPI Gridded Throughput | `(8, 73, 144)` | **19.69 ms** | — | **533,941 profiles/s** | 10,512 global profiles |

### 2. Pure-Rust v0.2 vs. v0.1.0 Release Highlights

| Kernel | Shape / Size | v0.2 Median | v0.1.0 Median | Speedup | Max Abs Diff |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `contour_build_arrow_segments` (`skyborn-plot`) | `200` contours | **0.0105 ms** | `0.2594 ms` | **24.80×** | `0.0` |
| `mk_score_var_sen_batch` (`skyborn-backend`) | `(60, 2000)` | **1.91 ms** | `37.69 ms` | **19.73×** | `0.0` |
| `mk_hamed_rao` (`skyborn-backend`) | `(60, 2000)` | **2.43 ms** | `42.98 ms` | **17.68×** | `7.28e-12` |
| `sen_slope_batch` (`skyborn-backend`) | `(60, 2000)` | **1.52 ms** | `26.69 ms` | **17.61×** | `0.0` |
| `bilinear_regrid_nd` (`skyborn-backend`) | `(12, 360, 181) → (180, 91)` | **0.17 ms** | `1.74 ms` | **10.38×** | `8.88e-16` |
| `gridfill_poisson` (`skyborn-backend`) | `(73, 144, 12)` | **8.47 ms** | `82.74 ms` | **9.77×** | `0.0` |
| `dcape_grid` (`skyborn-backend`) | `(11, 64, 128)` | **43.88 ms** | `268.61 ms` | **6.12×** | `1.85e-11` |
| `trace_ncl_glyphs` (`skyborn-plot` batch vs loop) | `400` glyphs | **0.43 ms** | `2.57 ms` | **5.92×** | `3.55e-15` |
| `conservative_regrid` (`skyborn-backend`) | `(12, 360, 181) → (180, 91)` | **21.99 ms** | `101.57 ms` | **4.62×** | `4.44e-16` |
| `cape_grid` (`skyborn-backend`) | `(11, 64, 128)` | **94.83 ms** | `424.44 ms` | **4.48×** | `1.84e-10` |
| `dbaroc_growth_rate_profiles` (`skyborn-backend`) | `(17, 600)` | **863.70 ms** | `2835.54 ms` | **3.28×** | `3.41e-19` |

### 3. Live `skyborn-spharm==0.2.0` (`S2N` C-Order `float32`)

| Grid | `nt` | `grdtospec` | `spectogrd` | `getvrtdivspec` | `getuv` | Round-Trip Max Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2.5°` Regular (`73×144`) | `64` | **1.18 ms** | **0.84 ms** | **2.92 ms** | **1.82 ms** | `1.49e-08` (`4.03e-16` in `float64`) |
| `1.0°` Regular (`181×360`) | `96` | **11.94 ms** | **9.68 ms** | **40.41 ms** | **32.05 ms** | `7.77e-09` |
| `0.5°` Regular (`361×720`) | `32` | **21.11 ms** | **19.41 ms** | **76.73 ms** | **59.72 ms** | `5.82e-09` |
| `F160` Gaussian (`160×320`) | `96` | **10.52 ms** | **8.35 ms** | **33.75 ms** | **23.32 ms** | `9.42e-09` |
| `F480` Gaussian (`960×1920`) | `8` | **70.47 ms** | **149.09 ms** | **421.09 ms** | **498.84 ms** | `3.53e-09` |
| `O80` Reduced (`27,840 pts`) | `32` | **3.86 ms** | **3.77 ms** | — | — | `6.54e-03` |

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
