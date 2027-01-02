/* ==========================================================================
   Skyborn v0.5.4 Docs — Theme Switcher, Bilingual EN/中文,
   4-Preset Interactive Split Live Stage, Marquee, Code Explorer,
   API Filter & Interactive Right-Hand Vertical Scroll Ruler
   BSD-3-Clause
   ========================================================================== */

(function () {
  'use strict';

  var I18N = {
    en: {
      'nav.menu': 'Menu',
      'nav.home': 'HOME',
      'nav.overview': 'OVERVIEW',
      'nav.ecosystem': 'ECOSYSTEM',
      'nav.architecture': 'ARCHITECTURE',
      'nav.benchmarks': 'BENCHMARKS',
      'nav.code': 'CODE',
      'nav.tutorials': 'TUTORIALS',
      'nav.migration': 'MIGRATION',
      'nav.api': 'API REFERENCE',
      'nav.changelog': 'CHANGELOG',
      'nav.getit': 'GET IT',
      'eye.skyborn': '01 / SKYBORN',
      'eye.skybornMeta': 'PURE PYTHON + PURE RUST · V0.5.4',
      'hero.title': 'Climate science, <em class="accent">accelerated</em> in Rust.',
      'hero.sub': 'Pure-Python orchestration toolkit (py3-none-any) powered by Pure-Rust extensions for spectral transforms, Mann–Kendall trends, atmospheric thermodynamics, regridding, and publication-grade plotting.',
      'hero.ctaInstall': 'PIP INSTALL SKYBORN',
      'hero.ctaApi': 'API REFERENCE →',
      'hero.ctaTut': 'TUTORIALS →',
      'hero.ctaGithub': 'GITHUB ↗',
      'hero.meta': 'BSD-3-CLAUSE · PYTHON 3.10–3.15 · LINUX · MACOS · WINDOWS · ZERO FORTRAN COMPILERS',
      'stage.p1': 'S2N Spharm',
      'stage.p2': 'Mann–Kendall',
      'stage.p3': 'Curly Vector',
      'stage.p4': 'GPI & Regrid',
      'stage.auto': 'AUTO-CYCLING',
      'stage.paused': 'PAUSED',
      'stage.pause': 'PAUSE',
      'stage.resume': 'RESUME',
      'marquee.pause': 'PAUSE',
      'marquee.resume': 'RESUME',
      'eye.ecosystem': '02 / ECOSYSTEM',
      'eye.ecosystemMeta': 'MODULAR CRATES · ZERO COMPILER SETUP',
      'eco.title': 'Six engines, <span class="accent">one import.</span>',
      'eco.lead': 'Drop-in skyborn.* namespaces backed by self-contained Rust wheels across macOS, Linux, and Windows.',
      'eco.c1Title': 'skyborn-backend',
      'eco.c1Desc': 'PyO3 + Rayon kernels for multidimensional Mann–Kendall &amp; Theil–Sen, GPI/CAPE/DCAPE/SRH, Poisson &amp; <code>SphericalPlan</code> gridfill, hybrid-to-pressure, conservative regridding, Eady growth rate, Lanczos, and causality.',
      'eco.c2Title': 'skyborn-spharm',
      'eco.c2Desc': 'Pure-Rust <code>_spharm_rs</code> (<code>faer</code> + <code>rustfft</code>) delivering zero-copy C-order &amp; <code>S2N</code> transforms, native <code>f32</code>/<code>f64</code>, high-res <code>F480</code> (960×1920), and reduced Gaussian <code>O80</code>–<code>O1280</code> grids.',
      'eco.c3Title': 'skyborn-plot',
      'eco.c3Desc': 'Pure-Rust <code>_plot_rs</code> vector &amp; contour geometry engine powering NCL-style <code>curly_vector</code> (<code>color_along_curve</code>, <code>avoid_overlap</code>, <code>cyclic</code>/<code>polar</code>), <code>curly_vector_key</code>, <code>arrow_contour</code>, <code>shadow_contourf</code>, isotropic &amp; global-pattern <code>scatter</code> stippling, and <code>gradient_fill_between</code>.',
      'eco.c4Title': 'Interp &amp; GridFill',
      'eco.c4Desc': '<code>BilinearRegridder</code>, <code>ConservativeRegridder</code>, <code>NearestRegridder</code>, WRF curvilinear remapping (<code>rcm2points</code> / <code>rcm2rgrid</code>), hybrid-sigma levels, and unified <code>skyborn.gridfill</code> (<code>gridfill</code>, <code>gridfill_vector</code>, <code>GridFillPlan</code>, <code>SphericalPlan</code>, <code>fill</code>).',
      'eco.c5Title': 'Attribution &amp; Causality',
      'eco.c5Desc': 'Regularized Optimal Fingerprinting (<code>skyborn.ROF</code>), emergent constraint PDFs, Granger &amp; Liang–Kleeman information flow with AR(1) / phase-randomized surrogates, and climate index regressions.',
      'eco.c6Title': 'Optional Feature Extras',
      'eco.c6Desc': 'Add optional dependencies on demand: <code>skyborn[meteo]</code> (MetPy), <code>skyborn[causality]</code> (statsmodels), <code>skyborn[dask]</code> (chunked workflows), <code>skyborn[regrid]</code> (scikit-learn), or <code>skyborn[all]</code>; plus <code>skyborn[cdo]</code> (bundled CDO CLI) and <code>skyborn[grib]</code> (cfgrib + eccodes).',
      'eye.architecture': '03 / ARCHITECTURE',
      'eye.architectureMeta': 'HATCHLING WHEEL · PURE-RUST CRATES',
      'arch.title': 'Pure-Python facade, <span class="accent">Rust speed.</span>',
      'arch.lead': 'Every skyborn.* call preserves familiar NumPy and xarray ergonomics while dispatching hot loops to compiled Rust cores.',
      'arch.plateCap': 'FIG 01 · SKYBORN ECOSYSTEM ARCHITECTURE — PY3-NONE-ANY ORCHESTRATION OVER THREE RUST CRATES',
      'arch.descToggle': 'TEXT DESCRIPTION OF ARCHITECTURE DIAGRAM',
      'arch.descBody': '<p>Skyborn v0.5.4 is packaged as a pure-Python <code>py3-none-any</code> wheel (Hatchling, Python 3.10+) with zero Fortran or C compiler requirements, integrating NumPy, xarray, Dask, Matplotlib, and Cartopy across four top-level namespace groups (<code>skyborn.calc</code> &amp; <code>ROF</code>, <code>skyborn.interp</code> &amp; <code>gridfill</code>, <code>skyborn.spharm</code> / <code>windspharm</code>, and <code>skyborn.plot</code> &amp; <code>cdo</code>).</p><ul><li><strong>skyborn-backend</strong> (Pure Rust <code>_backend_rs</code>, PyO3 + Rayon): Mann–Kendall v2 &amp; Theil–Sen batch trends, GPI/CAPE/DCAPE/SRH thermodynamics, Poisson &amp; <code>SphericalPlan</code> gridfill, hybrid-to-pressure and bilinear/conservative regridding, Eady growth rate, Lanczos filtering, and causality.</li><li><strong>skyborn-spharm</strong> (Pure Rust <code>_spharm_rs</code>, faer + rustfft): zero-copy C-order &amp; S2N spherical harmonic transforms, native float32/float64 with f64 tables, F480 (960×1920) high-resolution grids, reduced Gaussian O80–O1280 grids, and drop-in <code>Spharmt</code> &amp; <code>VectorWind</code> APIs.</li><li><strong>skyborn-plot</strong> (Pure Rust <code>_plot_rs</code>, PyO3 + Rayon): NCL-style <code>curly_vector</code> integration, batched glyph tracing &amp; thinning, swept &amp; open contour arrowheads, <code>ref_length_px</code> cross-panel key scaling, and Cartopy maps &amp; vertical profiles.</li><li><strong>Optional [cdo]</strong> (<code>pip install "skyborn[cdo]"</code> → <code>skyborn-cdo</code>): bundled CDO CLI binary for Linux x86_64, macOS arm64, and Windows AMD64.</li></ul>',
      'eye.benchmarks': '04 / BENCHMARKS',
      'eye.benchmarksMeta': 'PURE-RUST CORES · ZERO-COPY PYTHON',
      'bench.title': 'Up to 633× faster. <span class="accent">Exact parity.</span>',
      'bench.lead': 'Verified median wall-clock speedups comparing Skyborn Pure-Rust kernels and zero-copy Python wrappers against pymannkendall, tcpyPI, legacy Fortran/C, and prior releases.',
      'bench.s1Label': 'MK HAMED–RAO',
      'bench.s1Sub': '0.63 ms vs 400.96 ms (pymannkendall)',
      'bench.s2Label': 'ROF MONTE CARLO',
      'bench.s2Sub': '11.37 ms vs 6231.2 ms (4,000 samples)',
      'bench.s3Label': 'ROF LEDOIT–WOLF',
      'bench.s3Sub': '0.158 ms vs 8.20 ms (200×39 creg)',
      'bench.s4Label': 'LANCZOS 1D & COLD PLOT',
      'bench.s4Sub': '23.92× batch · 16.90× lazy plot import',
      'bench.plateCap': 'FIG 02 · PURE-RUST KERNELS & ZERO-COPY PYTHON BENCHMARKS',
      'bench.descToggle': 'TEXT DESCRIPTION OF BENCHMARK CHART',
      'bench.descBody': '<p>Two-panel benchmark summary comparing median wall-clock timings for Skyborn Pure-Rust core kernels (left, logarithmic milliseconds) and vectorized Python / lazy import gains (right, speedup multiplier).</p><ul><li><strong>Pure-Rust Core Kernels:</strong> MK Hamed–Rao (60×500): 0.63 ms vs. 400.96 ms (633.3×); MK Original (60×2000): 2.59 ms vs. 1465.5 ms (566.9×); CAPE Grid (11×64×128): 7.74 ms vs. 382.03 ms (49.39×); GPI Gridded (8×32×64): 1.30 ms vs. 37.44 ms (28.80×); Conservative Regrid (12×360×181): 2.92 ms vs. 74.39 ms (25.46×).</li><li><strong>Vectorized Python &amp; Lazy Import Gains:</strong> ROF Monte Carlo (n=4000): 11.37 vs. 6231.2 ms (548.20×); ROF Ledoit–Wolf creg (200×39): 0.158 vs. 8.20 ms (52.05×); Lanczos 1D Batch (2000×365): 6.78 vs. 162.26 ms (23.92×); cold <code>import skyborn.plot</code>: 95.5 vs. 1613.9 ms (16.90×); Lanczos 3D Reflect (12×73×144): 1.64 vs. 23.61 ms (14.44×); 4D Regrid Bilinear / Conservative: 2.77 vs. 12.03 ms (4.34× / 3.56×).</li><li><strong>Additional highlights:</strong> Geostrophic wind 3.16×; Spharm F480 S2N transform 70.47 ms (error 3.53e−9 vs. f64).</li></ul>',
      'bench.note': 'MEDIAN WALL-CLOCK SPEEDUPS VERIFIED WITH FULL NUMERICAL PARITY AGAINST REFERENCE IMPLEMENTATIONS AND PRIOR RELEASES',
      'btab.kernel': 'Kernel / Workload',
      'btab.skyborn': 'Skyborn Rust',
      'btab.baseline': 'Baseline',
      'btab.parity': 'Parity / Accuracy',
      'btab.speedup': 'Speedup',
      'eye.code': '05 / CODE',
      'eye.codeMeta': 'WINDSPHARM · MK · PLOT · GRIDFILL · GPI',
      'code.title': 'Clean Python API, <span class="accent">built for xarray.</span>',
      'code.lead': 'Explore real workflows across spherical harmonics, trend detection, curly vectors, gap filling, and thermodynamics.',
      'tab.spharm': 'Spharm & Wind',
      'tab.mk': 'Mann–Kendall',
      'tab.plot': 'Curly Vector',
      'tab.interp': 'GridFill & Interp',
      'tab.thermo': 'GPI & CAPE',
      'btn.copy': 'COPY',
      'btn.copied': 'COPIED',
      'eye.tutorials': '06 / TUTORIALS',
      'eye.tutorialsMeta': 'PUBLICATION FIGURES · ERA5 & GPCP',
      'tut.title': 'Reproducible <span class="accent">notebooks.</span>',
      'tut.lead': 'End-to-end climate diagnostics and publication-ready Cartopy figures synced with skyborn-tutorials.',
      'tut.viewAll': 'OPEN TUTORIAL HUB →',
      'eye.getit': '07 / GET SKYBORN',
      'eye.getitMeta': 'PYPI · RTD · GITHUB PAGES · ZENODO',
      'get.title': 'Install <span class="accent">in seconds.</span>',
      'get.lead': 'Prebuilt wheels across Python 3.10–3.15 with zero compiler dependencies.',
      'get.pkgHead': 'PYTHON PACKAGE & EXTRAS',
      'get.altLabel': 'OPTIONAL EXTRAS & SOURCE INSTALL',
      'get.resHead': 'DOCUMENTATION & CITATION',
      'get.apiBtn': 'API REFERENCE →',
      'get.tutBtn': 'TUTORIALS →',
      'get.chgBtn': 'CHANGELOG →',
      'get.repoBtn': 'GITHUB REPO ↗',
      'foot.copy': 'SKYBORN V0.5.4 · BSD-3-CLAUSE · SKYBORN-ORG',
      'foot.home': 'HOME',
      'foot.api': 'API REFERENCE',
      'foot.tut': 'TUTORIALS',
      'foot.migration': 'MIGRATION',
      'foot.chg': 'CHANGELOG',
      'foot.github': 'GITHUB',
      'foot.issues': 'ISSUES',
      'foot.top': 'TOP ↑',
      /* Subpages */
      'api.eye': 'API REFERENCE · V0.5.4',
      'api.eyeMeta': '9 SUBMODULES · PURE-PYTHON + RUST',
      'api.title': 'Complete <span class="accent">API surface.</span>',
      'api.lead': 'Authoritative reference for every public namespace in skyborn 0.5.4.',
      'api.filterLabel': 'FILTER API',
      'api.filterPlaceholder': 'Filter symbols or parameters (e.g. curly, ref_length_px, CAPE)...',
      'api.filterAriaLabel': 'Filter API symbols or parameters',
      'api.expandAll': 'EXPAND ALL',
      'api.collapseAll': 'COLLAPSE ALL',
      'api.filterStatusAll': '{total} SYMBOLS',
      'api.filterStatusMatch': 'SHOWING {visible} OF {total} SYMBOLS',
      'api.copyLink': 'COPY LINK',
      'api.linkCopied': 'LINK COPIED',
      'api.copyLinkAria': 'Copy link to {name}',
      'api.emptyTitle': 'No matching API symbols',
      'api.emptyHint': 'Try a module name, function name, or parameter keyword, or clear the filter to restore all symbols.',
      'api.clearFilter': 'CLEAR FILTER',
      'tutpage.eye': 'TUTORIALS & GALLERY',
      'tutpage.eyeMeta': 'SKYBORN-TUTORIALS · ERA5 · GPCP',
      'tutpage.title': 'Applied <span class="accent">climate workflows.</span>',
      'tutpage.lead': 'Curated scientific notebooks pairing Skyborn computational cores with skyborn.plot publication figures.',
      'tutpage.readTutorial': 'READ INTERACTIVE TUTORIAL →',
      'mig.eye': 'MIGRATION GUIDE',
      'mig.eyeMeta': 'NCL · METPY · GEOCAT · WINDSPHARM · PYMANNKENDALL',
      'mig.title': 'Migrate to <span class="accent">Skyborn in minutes.</span>',
      'mig.lead': 'Side-by-side function mappings and offline runnable snippets powered by skyborn.datasets for scientists switching from NCL, MetPy, GeoCAT, windspharm, and pymannkendall.',
      'chg.eye': 'RELEASE HISTORY',
      'chg.eyeMeta': 'CHANGELOG · V0.3.6 – V0.5.4',
      'chg.title': 'Version <span class="accent">changelog.</span>',
      'chg.lead': 'Evolution from monolithic extensions to Pure-Python orchestration over three Pure-Rust crates.',
      /* Page titles & ARIA */
      'title.index': 'Skyborn v0.5.4 — Pure-Python Climate Science, Accelerated in Rust',
      'title.tutorials': 'Tutorials & Gallery — Skyborn v0.5.4',
      'title.migration': 'Migration Guide — Skyborn v0.5.4',
      'aria.home': 'Skyborn home',
      'aria.primaryNav': 'Primary navigation',
      'aria.langSwitcher': 'Language switcher',
      'aria.themeToggle': 'Toggle color theme',
      'aria.themeTitle': 'Toggle theme',
      'aria.themeToLight': 'Switch to light theme',
      'aria.themeToDark': 'Switch to dark theme',
      'aria.copyInstall': 'Copy pip install skyborn command',
      'aria.copyAlt': 'Copy optional extras and source install commands',
      'status.copied': 'Copied to clipboard',
      'aria.sectionShortcuts': 'Section shortcuts',
      'aria.scrollRuler': 'Page scroll ruler',
      'aria.pageNavAside': 'Page navigation and scroll ruler',
      'aria.stageRegion': 'Interactive kernel preview',
      'aria.stagePause': 'Pause kernel preview auto-cycling',
      'aria.stageResume': 'Resume kernel preview auto-cycling',
      'aria.marqueeRegion': 'Skyborn capabilities marquee',
      'aria.marqueePause': 'Pause capabilities marquee',
      'aria.marqueeResume': 'Resume capabilities marquee',
      'aria.benchRegion': 'Verified benchmark highlights'
    },
    zh: {
      'nav.menu': '菜单',
      'nav.home': '首页',
      'nav.overview': '概览',
      'nav.ecosystem': '生态架构',
      'nav.architecture': '内核流水线',
      'nav.benchmarks': '性能基准',
      'nav.code': '代码示例',
      'nav.tutorials': '教程图库',
      'nav.migration': '迁移指南',
      'nav.api': 'API 参考',
      'nav.changelog': '更新日志',
      'nav.getit': '快速安装',
      'eye.skyborn': '01 / SKYBORN',
      'eye.skybornMeta': '纯 PYTHON 编排 + 纯 RUST 内核 · V0.5.4',
      'hero.title': '气候科学计算，<em class="accent">纯 Rust 原生加速</em>。',
      'hero.sub': '纯 Python 通用编排层（py3-none-any），底层由三大纯 Rust 扩展引擎驱动：球谐变换、Mann–Kendall 批量检验、热带气旋热力诊断、网格插值与出版级流线绘图。',
      'hero.ctaInstall': 'PIP INSTALL SKYBORN',
      'hero.ctaApi': 'API 参考 →',
      'hero.ctaTut': '应用教程 →',
      'hero.ctaGithub': 'GITHUB 仓库 ↗',
      'hero.meta': 'BSD-3-CLAUSE · PYTHON 3.10–3.15 · LINUX · MACOS · WINDOWS · 零 FORTRAN 编译器',
      'stage.p1': 'S2N 球谐变换',
      'stage.p2': 'Mann–Kendall',
      'stage.p3': '弯曲矢量绘图',
      'stage.p4': 'GPI 与重网格',
      'stage.auto': '自动轮播',
      'stage.paused': '已暂停',
      'stage.pause': '暂停',
      'stage.resume': '继续',
      'marquee.pause': '暂停',
      'marquee.resume': '继续',
      'eye.ecosystem': '02 / 生态架构',
      'eye.ecosystemMeta': '三大 RUST 引擎 · 零编译环境依赖',
      'eco.title': '六大核心引擎，<span class="accent">统一导入。</span>',
      'eco.lead': '完全兼容 skyborn.* 命名空间，跨 macOS、Linux 与 Windows 提供自包含预编译轮子。',
      'eco.c1Title': 'skyborn-backend',
      'eco.c1Desc': '基于 PyO3 + Rayon 的纯 Rust 计算内核：多维 Mann–Kendall 与 Theil–Sen、GPI/CAPE/DCAPE/SRH、Poisson 与 <code>SphericalPlan</code> 缺测填充、混合坐标插值、守恒重网格、Eady 增长率、Lanczos 滤波与因果检验。',
      'eco.c2Title': 'skyborn-spharm',
      'eco.c2Desc': '纯 Rust <code>_spharm_rs</code>（<code>faer</code> + <code>rustfft</code>）：零拷贝 C-order 与南向北（<code>S2N</code>）球谐变换、原生 <code>f32</code>/<code>f64</code>、高分辨率 <code>F480</code>（960×1920）及约化高斯网格 <code>O80</code>–<code>O1280</code>。',
      'eco.c3Title': 'skyborn-plot',
      'eco.c3Desc': '纯 Rust <code>_plot_rs</code> 矢量与等值线几何引擎：支持 NCL 风格 <code>curly_vector</code>（连续着色、防重叠、周期经度与极坐标）、<code>curly_vector_key</code>、箭头等值线 <code>arrow_contour</code>、阴影填充、各向同性与全局晶格 <code>scatter</code> 打点及渐变填色。',
      'eco.c4Title': '网格插值与缺测填充',
      'eco.c4Desc': '提供双线性/守恒/最近邻重网格类、WRF 曲线网格插值（<code>rcm2points</code> / <code>rcm2rgrid</code>）、混合垂直层转换以及统一 <code>skyborn.gridfill</code>（<code>gridfill</code>、<code>gridfill_vector</code>、<code>GridFillPlan</code>、<code>SphericalPlan</code>、<code>fill</code>）。',
      'eco.c5Title': '归因分析与因果推断',
      'eco.c5Desc': '集成最优指纹归因（<code>skyborn.ROF</code>）、涌现约束（Emergent Constraints）、Granger 与 Liang–Kleeman 信息流因果及气候指数空间回归。',
      'eco.c6Title': '按需安装可选扩展',
      'eco.c6Desc': '按需启用可选依赖：<code>skyborn[meteo]</code>（MetPy）、<code>skyborn[causality]</code>（statsmodels）、<code>skyborn[dask]</code>（Dask 分块计算）、<code>skyborn[regrid]</code>（scikit-learn）或 <code>skyborn[all]</code>（全部科研扩展）；另提供 <code>skyborn[cdo]</code>（内置 CDO 命令行）与 <code>skyborn[grib]</code>（cfgrib + eccodes）。',
      'eye.architecture': '03 / 内核流水线',
      'eye.architectureMeta': 'HATCHLING 纯 PYTHON · 纯 RUST 引擎',
      'arch.title': 'Python 易用接口，<span class="accent">Rust 极致算力。</span>',
      'arch.lead': '保留熟悉的 NumPy 与 xarray 科学工作流，将全部计算密集与几何追踪热路径无缝下沉至 Rust。',
      'arch.plateCap': 'FIG 01 · SKYBORN 生态架构 — PY3-NONE-ANY 编排层与三大纯 RUST 核心包',
      'arch.descToggle': '架构图文字说明',
      'arch.descBody': '<p>Skyborn v0.5.4 以纯 Python <code>py3-none-any</code> 包发布（Hatchling，Python 3.10+，无需 Fortran/C 编译器），整合 NumPy、xarray、Dask、Matplotlib 与 Cartopy，对外提供四大命名空间组（<code>skyborn.calc</code> 与 <code>ROF</code>、<code>skyborn.interp</code> 与 <code>gridfill</code>、<code>skyborn.spharm</code> / <code>windspharm</code>、<code>skyborn.plot</code> 与 <code>cdo</code>）。</p><ul><li><strong>skyborn-backend</strong>（纯 Rust <code>_backend_rs</code>，PyO3 + Rayon）：Mann–Kendall v2 与 Theil–Sen 批量趋势、GPI/CAPE/DCAPE/SRH 热力学、Poisson 与 <code>SphericalPlan</code> 缺测填充、混合坐标转气压层及双线性/守恒重网格、Eady 增长率、Lanczos 滤波与因果分析。</li><li><strong>skyborn-spharm</strong>（纯 Rust <code>_spharm_rs</code>，faer + rustfft）：零拷贝 C-order 与 S2N 球谐变换、原生 float32/float64、F480（960×1920）高分辨率网格、O80–O1280 约化高斯网格及 <code>Spharmt</code> / <code>VectorWind</code> 接口。</li><li><strong>skyborn-plot</strong>（纯 Rust <code>_plot_rs</code>，PyO3 + Rayon）：NCL 风格 <code>curly_vector</code> 曲线矢量、批量图元追踪与抽稀、方向箭头等值线、跨子图 <code>ref_length_px</code> 比例尺及 Cartopy 地图与垂直剖面。</li><li><strong>可选 [cdo]</strong>（<code>pip install "skyborn[cdo]"</code> → <code>skyborn-cdo</code>）：内置支持 Linux x86_64、macOS arm64 与 Windows AMD64 的 CDO 命令行工具。</li></ul>',
      'eye.benchmarks': '04 / 性能基准',
      'eye.benchmarksMeta': '纯 RUST 内核 · 零拷贝 PYTHON',
      'bench.title': '最高提速 633 倍，<span class="accent">数值严格对齐。</span>',
      'bench.lead': '中位耗时实测加速比，展示 Skyborn 纯 Rust 内核与零拷贝 Python 编排层相对 pymannkendall、tcpyPI、旧版 Fortran/C 及早期版本的性能提升。',
      'bench.s1Label': 'MK HAMED–RAO',
      'bench.s1Sub': '0.63 ms 对比 400.96 ms (pymannkendall)',
      'bench.s2Label': 'ROF 蒙特卡洛',
      'bench.s2Sub': '11.37 ms 对比 6231.2 ms (4,000 次采样)',
      'bench.s3Label': 'ROF LEDOIT–WOLF',
      'bench.s3Sub': '0.158 ms 对比 8.20 ms (200×39 creg)',
      'bench.s4Label': 'LANCZOS 与 PLOT 冷启动',
      'bench.s4Sub': '批处理 23.92× · 惰性导入 16.90×',
      'bench.plateCap': 'FIG 02 · 纯 RUST 内核与零拷贝 PYTHON 性能基准',
      'bench.descToggle': '性能基准图文字说明',
      'bench.descBody': '<p>双面板性能基准汇总图，左侧以对数毫秒尺度对比纯 Rust 核心算子中位耗时，右侧展示向量化 Python 与惰性导入加速比。</p><ul><li><strong>纯 Rust 核心算子：</strong>MK Hamed–Rao（60×500）：0.63 ms 对比 400.96 ms（633.3×）；MK Original（60×2000）：2.59 ms 对比 1465.5 ms（566.9×）；CAPE 网格（11×64×128）：7.74 ms 对比 382.03 ms（49.39×）；GPI 网格（8×32×64）：1.30 ms 对比 37.44 ms（28.80×）；守恒重网格（12×360×181）：2.92 ms 对比 74.39 ms（25.46×）。</li><li><strong>向量化 Python 与惰性导入：</strong>ROF 蒙特卡洛（n=4000）：11.37 对比 6231.2 ms（548.20×）；ROF Ledoit–Wolf creg（200×39）：0.158 对比 8.20 ms（52.05×）；Lanczos 1D 批处理（2000×365）：6.78 对比 162.26 ms（23.92×）；<code>import skyborn.plot</code> 冷启动：95.5 对比 1613.9 ms（16.90×）；Lanczos 3D 反射（12×73×144）：1.64 对比 23.61 ms（14.44×）；4D 双线性/守恒重网格：2.77 对比 12.03 ms（4.34× / 3.56×）。</li><li><strong>其他指标：</strong>地转风 3.16×；Spharm F480 S2N 变换 70.47 ms（相对 f64 误差 3.53e−9）。</li></ul>',
      'bench.note': '所有中位耗时加速比均在严格数值一致性校验下对比参考实现与早期版本实测',
      'btab.kernel': '计算核 / 负载规模',
      'btab.skyborn': 'Skyborn Rust',
      'btab.baseline': '对比基线',
      'btab.parity': '精度误差',
      'btab.speedup': '加速比',
      'eye.code': '05 / 代码示例',
      'eye.codeMeta': '风场球谐 · 趋势检验 · 绘图 · 插值 · 热力学',
      'code.title': '简洁直观的 <span class="accent">xarray 科学接口。</span>',
      'code.lead': '覆盖球谐风场分解、多维趋势检验、NCL 弯曲矢量、缺测填充与热带气旋热力学诊断。',
      'tab.spharm': '球谐与风场',
      'tab.mk': 'Mann–Kendall',
      'tab.plot': '弯曲矢量绘图',
      'tab.interp': '缺测填充与插值',
      'tab.thermo': 'GPI 与 CAPE',
      'btn.copy': '复制',
      'btn.copied': '已复制',
      'eye.tutorials': '06 / 教程图库',
      'eye.tutorialsMeta': '出版级绘图 · ERA5 与 GPCP 实测',
      'tut.title': '可复现的 <span class="accent">科研教程。</span>',
      'tut.lead': '配套 skyborn-tutorials 仓库，提供真实 ERA5 与 GPCP 气候诊断与 出版级 Cartopy 制图范例。',
      'tut.viewAll': '进入教程中心 →',
      'eye.getit': '07 / 快速安装',
      'eye.getitMeta': 'PYPI · RTD · GITHUB PAGES · ZENODO',
      'get.title': '几秒即可 <span class="accent">安装就绪。</span>',
      'get.lead': '全面支持 Python 3.10–3.15，开箱即用无需配置任何本地编译器。',
      'get.pkgHead': 'PYTHON 安装包与可选扩展',
      'get.altLabel': '可选扩展与源码安装',
      'get.resHead': '文档导航与学术引用',
      'get.apiBtn': 'API 参考 →',
      'get.tutBtn': '教程中心 →',
      'get.chgBtn': '更新日志 →',
      'get.repoBtn': 'GITHUB 仓库 ↗',
      'foot.copy': 'SKYBORN V0.5.4 · BSD-3-CLAUSE · SKYBORN-ORG',
      'foot.home': '首页',
      'foot.api': 'API 参考',
      'foot.tut': '教程图库',
      'foot.migration': '迁移指南',
      'foot.chg': '更新日志',
      'foot.github': 'GITHUB',
      'foot.issues': '问题反馈',
      'foot.top': '顶部 ↑',
      /* Subpages */
      'api.eye': 'API 参考手册 · V0.5.4',
      'api.eyeMeta': '9 大核心模块 · PURE-PYTHON + RUST',
      'api.title': '完整 <span class="accent">API 参考。</span>',
      'api.lead': 'Skyborn 0.5.4 全部公开模块、类与函数签名速查。',
      'api.filterLabel': '筛选 API',
      'api.filterPlaceholder': '按符号或参数筛选（如 curly、ref_length_px、CAPE）...',
      'api.filterAriaLabel': '筛选 API 符号或参数',
      'api.expandAll': '全部展开',
      'api.collapseAll': '全部折叠',
      'api.filterStatusAll': '共 {total} 个符号',
      'api.filterStatusMatch': '显示 {visible} / {total} 个符号',
      'api.copyLink': '复制链接',
      'api.linkCopied': '已复制链接',
      'api.copyLinkAria': '复制 {name} 的链接',
      'api.emptyTitle': '未找到匹配的 API 符号',
      'api.emptyHint': '请尝试输入模块名、函数名或参数关键字，或清除筛选以恢复全部符号。',
      'api.clearFilter': '清除筛选',
      'tutpage.eye': '科研教程与绘图示例',
      'tutpage.eyeMeta': 'SKYBORN-TUTORIALS · ERA5 · GPCP',
      'tutpage.title': '实战 <span class="accent">气候分析工作流。</span>',
      'tutpage.lead': '结合真实再分析资料与 skyborn.plot 出版级绘图组件的可复现 Notebook 教程。',
      'tutpage.readTutorial': '阅读交互式教程 →',
      'mig.eye': '迁移指南',
      'mig.eyeMeta': 'NCL · METPY · GEOCAT · WINDSPHARM · PYMANNKENDALL',
      'mig.title': '几分钟平滑迁移至 <span class="accent">Skyborn。</span>',
      'mig.lead': '为从 NCL、MetPy、GeoCAT、windspharm 与 pymannkendall 迁移的科研人员提供函数对照表及基于 skyborn.datasets 的离线可运行对比示例。',
      'chg.eye': '版本演进历史',
      'chg.eyeMeta': '更新日志 · V0.3.6 – V0.5.4',
      'chg.title': '版本 <span class="accent">更新日志。</span>',
      'chg.lead': '从单体扩展演进为纯 Python 编排 + 三大纯 Rust 计算内核。',
      /* Page titles & ARIA */
      'title.index': 'Skyborn v0.5.4 — 纯 Python 气候科学计算，纯 Rust 原生加速',
      'title.tutorials': '科研教程与绘图示例 — Skyborn v0.5.4',
      'title.migration': '迁移指南 — Skyborn v0.5.4',
      'aria.home': 'Skyborn 首页',
      'aria.primaryNav': '主导航',
      'aria.langSwitcher': '语言切换',
      'aria.themeToggle': '切换配色主题',
      'aria.themeTitle': '切换主题',
      'aria.themeToLight': '切换为浅色主题',
      'aria.themeToDark': '切换为深色主题',
      'aria.copyInstall': '复制 pip install skyborn 安装命令',
      'aria.copyAlt': '复制可选扩展与源码安装命令',
      'status.copied': '已复制到剪贴板',
      'aria.sectionShortcuts': '章节快捷导航',
      'aria.scrollRuler': '页面滚动标尺',
      'aria.pageNavAside': '页面导航与滚动标尺',
      'aria.stageRegion': '交互式内核预览',
      'aria.stagePause': '暂停内核预览自动轮播',
      'aria.stageResume': '继续内核预览自动轮播',
      'aria.marqueeRegion': 'Skyborn 能力跑马灯',
      'aria.marqueePause': '暂停能力跑马灯',
      'aria.marqueeResume': '继续能力跑马灯',
      'aria.benchRegion': '实测性能基准摘要'
    }
  };

  var MARQUEE_ITEMS = {
    en: [
      'Pure-Rust _backend_rs + _spharm_rs + _plot_rs',
      'Zero Fortran or C Compiler Required',
      '633× Faster Mann–Kendall Hamed–Rao',
      'Zero-Copy S2N C-Order Spharm (F480)',
      'Reduced Gaussian O80–O1280 Grids',
      'NCL-Style curly_vector & arrow_contour',
      '1.57M GPI Profiles / sec',
      'Poisson & SphericalPlan GridFill',
      'Conservative & Hybrid-Pressure Regridding',
      'Liang–Kleeman Causality & ROF Attribution',
      'Universal py3-none-any Wheel',
      'Python 3.10–3.15 Across Linux · macOS · Windows'
    ],
    zh: [
      '纯 Rust 三大引擎 (_backend_rs · _spharm_rs · _plot_rs)',
      '零 Fortran / C 编译器依赖',
      'Mann–Kendall Hamed–Rao 提速 633 倍',
      '零拷贝 S2N C-Order 球谐变换 (F480)',
      '约化高斯网格 O80–O1280 支持',
      'NCL 风格 curly_vector 与箭头等值线',
      'GPI 吞吐 157 万廓线/秒',
      'Poisson 与 SphericalPlan 缺测填充',
      '守恒重网格与混合垂直坐标插值',
      'Liang 信息流因果与 ROF 最优指纹',
      '通用 py3-none-any 安装包',
      '全平台 Python 3.10–3.15 支持'
    ]
  };

  var STAGE_ORDER = ['spharm', 'mk', 'plot', 'thermo'];
  var STAGE_PRESETS = {
    spharm: {
      en: {
        cmd: 'from skyborn.spharm import SpharmTransform\nsht = SpharmTransform(1920, 960, gridtype="gaussian", lat_order="S2N")\nspec = sht.grdtospec(era5_t2m_s2n, ntrunc=85)\nsmooth = sht.spectogrd(spec)',
        out: '✓ F480 (960×1920) S2N C-order transform\n✓ T85 spectral truncation · zero N2S copy',
        title: 'skyborn.spharm · F480 S2N Spectral',
        m1k: 'Grid Resolution', m1v: 'F480 (960×1920)',
        m2k: 'S2N Grd Time', m2v: '70.47 ms (nt=8)',
        m3k: 'Parity Error', m3v: '3.53e−9 vs f64',
        m4k: 'Dtypes / Layout', m4v: 'f32/f64 · C-order',
        note: 'Backed by skyborn-spharm (faer + rustfft) · drop-in Spharmt & VectorWind'
      },
      zh: {
        cmd: 'from skyborn.spharm import SpharmTransform\nsht = SpharmTransform(1920, 960, gridtype="gaussian", lat_order="S2N")\nspec = sht.grdtospec(era5_t2m_s2n, ntrunc=85)\nsmooth = sht.spectogrd(spec)',
        out: '✓ F480 (960×1920) S2N C-order 球谐变换\n✓ T85 三角截断平滑 · 零纬度翻转拷贝',
        title: 'skyborn.spharm · F480 S2N 谱变换',
        m1k: '网格分辨率', m1v: 'F480 (960×1920)',
        m2k: 'S2N 逆变换耗时', m2v: '70.47 ms (nt=8)',
        m3k: '数值误差', m3v: '3.53e−9 vs f64',
        m4k: '精度与内存序', m4v: 'f32/f64 · C-order',
        note: '由 skyborn-spharm (faer + rustfft) 驱动 · 兼容 Spharmt 与 VectorWind'
      }
    },
    mk: {
      en: {
        cmd: 'from skyborn.calc import mann_kendall_xarray\nres = mann_kendall_xarray(\n    gpcp_precip, test="hamed_rao", alpha=0.05\n)',
        out: '✓ Rayon batch kernel across (lat, lon) grid\n✓ Exact τ / z parity (0.0 diff vs pymannkendall)',
        title: 'skyborn.calc · Multidimensional MK',
        m1k: 'Hamed–Rao (60×500)', m1v: '0.63 ms',
        m2k: 'vs pymannkendall', m2v: '633.3× faster',
        m3k: 'Original MK', m3v: '566.9× faster',
        m4k: 'Supported Tests', m4v: '10 MK families',
        note: 'Returns trend, p, z, tau, s, var_s, slope (Theil–Sen) as xarray.Dataset'
      },
      zh: {
        cmd: 'from skyborn.calc import mann_kendall_xarray\nres = mann_kendall_xarray(\n    gpcp_precip, test="hamed_rao", alpha=0.05\n)',
        out: '✓ Rayon 多线程并行批处理 (lat, lon) 格点\n✓ τ / z 统计量与 pymannkendall 零误差对齐',
        title: 'skyborn.calc · 多维 Mann–Kendall',
        m1k: 'Hamed–Rao (60×500)', m1v: '0.63 ms',
        m2k: '对比 pymannkendall', m2v: '提速 633.3×',
        m3k: 'Original MK', m3v: '提速 566.9×',
        m4k: '支持检验族', m4v: '10 种 MK 变体',
        note: '直接返回包含 trend、p、z、tau、Theil–Sen 斜率的 xarray.Dataset'
      }
    },
    plot: {
      en: {
        cmd: 'from skyborn.plot import curly_vector, curly_vector_key\ncv = curly_vector(ds, x="lon", y="lat", u="u", v="v",\n    ax=ax, transform=ccrs.PlateCarree(),\n    density=0.9, ref_magnitude=25.0, ref_length=0.1)\ncurly_vector_key(cv, ax=ax, U=25.0, label="25 m/s")',
        out: '✓ Rust-traced curved streamline glyphs\n✓ Cross-panel ref_length_px scaling + Cartopy wrap',
        title: 'skyborn.plot · NCL Curly Vector',
        m1k: 'Contour Arrows', m1v: '24.80× faster',
        m2k: 'E2E Agg (73×144)', m2v: '39.02 ms',
        m3k: 'Stippling', m3v: 'Isotropic & pattern',
        m4k: 'Axes Helpers', m4v: 'add_centered_axes',
        note: 'Backed by skyborn-plot (_plot_rs) · color_along_curve, avoid_overlap & Cartopy native'
      },
      zh: {
        cmd: 'from skyborn.plot import curly_vector, curly_vector_key\ncv = curly_vector(ds, x="lon", y="lat", u="u", v="v",\n    ax=ax, transform=ccrs.PlateCarree(),\n    density=0.9, ref_magnitude=25.0, ref_length=0.1)\ncurly_vector_key(cv, ax=ax, U=25.0, label="25 m/s")',
        out: '✓ Rust 批量流线积分与候选题点抽稀\n✓ 支持跨子图 ref_length_px 统一比例尺与 Cartopy',
        title: 'skyborn.plot · NCL 弯曲矢量',
        m1k: '等值线箭头核', m1v: '提速 24.80×',
        m2k: '端到端渲染 (73×144)', m2v: '39.02 ms',
        m3k: '显著性打点', m3v: '各向同性与全局晶格',
        m4k: '子图色标辅助', m4v: 'add_centered_axes',
        note: '由 skyborn-plot (_plot_rs) 驱动 · 支持连续着色、防重叠与 Cartopy 地图'
      }
    },
    thermo: {
      en: {
        cmd: 'from skyborn.calc import potential_intensity\nfrom skyborn.interp import ConservativeRegridder\npmin, vmax, ifl = potential_intensity(sst_k, psl_pa, p_mb, t_k, q_kgkg)\nregridder = ConservativeRegridder(src_grid, dst_grid)',
        out: '✓ 1.57M GPI profiles/s on global 2.5° grids\n✓ Exact conservative area-weighted remapping',
        title: 'skyborn.calc & interp · Thermo & Regrid',
        m1k: 'GPI Gridded', m1v: '1.30 ms (28.8×)',
        m2k: 'CAPE (11×64×128)', m2v: '7.74 ms (49.4×)',
        m3k: 'DCAPE Grid', m3v: '4.56 ms (41.7×)',
        m4k: 'Conserv. Regrid', m4v: '2.92 ms (25.5×)',
        note: 'Backed by skyborn-backend (_backend_rs) · zero-copy C-order Rust kernels'
      },
      zh: {
        cmd: 'from skyborn.calc import potential_intensity\nfrom skyborn.interp import ConservativeRegridder\npmin, vmax, ifl = potential_intensity(sst_k, psl_pa, p_mb, t_k, q_kgkg)\nregridder = ConservativeRegridder(src_grid, dst_grid)',
        out: '✓ 2.5° 全球网格 GPI 吞吐达 157 万廓线/秒\n✓ 面积守恒与混合层插值全流程 Rust 加速',
        title: 'skyborn.calc & interp · 热力与重网格',
        m1k: '网格 GPI 耗时', m1v: '1.30 ms (28.8×)',
        m2k: 'CAPE (11×64×128)', m2v: '7.74 ms (49.4×)',
        m3k: 'DCAPE 网格', m3v: '4.56 ms (41.7×)',
        m4k: '守恒重网格', m4v: '2.92 ms (25.5×)',
        note: '由 skyborn-backend (_backend_rs) 驱动 · 零拷贝 C-order Rust 内核'
      }
    }
  };

  var CODE_SNIPPETS = {
    spharm: {
      code: [
        'import xarray as xr',
        'from skyborn.windspharm.xarray import VectorWind',
        'from skyborn.spharm import SpharmTransform',
        '',
        '# xarray VectorWind automatically handles latitude ordering & CF metadata',
        'ds = xr.open_dataset("era5_wind_200hpa.nc")',
        'vw = VectorWind(ds["u"], ds["v"])',
        'psi, chi = vw.sfvp()                  # Streamfunction & velocity potential',
        'u_rot, v_rot, u_div, v_div = vw.helmholtz()',
        'rws = vw.rossbywavesource()',
        '',
        '# High-res South-to-North (S2N) C-order transform on F480 Gaussian grid',
        'sht = SpharmTransform(1920, 960, gridtype="gaussian", lat_order="S2N")',
        'spec = sht.grdtospec(ds["t"].values, ntrunc=85)'
      ].join('\n'),
      footEn: 'VectorWind computes vorticity, divergence, Helmholtz decomposition, streamfunction, velocity potential, and Rossby wave source over Pure-Rust _spharm_rs.',
      footZh: 'VectorWind 基于纯 Rust _spharm_rs 计算涡度、散度、Helmholtz 分解、流函数、速度势与 Rossby 波源，xarray 接口自动适配纬度顺序。'
    },
    mk: {
      code: [
        'import xarray as xr',
        'from skyborn.calc import mann_kendall_xarray',
        '',
        'gpcp = xr.open_dataarray("gpcp_precip_monthly.nc")',
        '',
        '# Multidimensional Hamed–Rao modified Mann–Kendall + Theil–Sen slope',
        'mk = mann_kendall_xarray(',
        '    gpcp,',
        '    dim="time",',
        '    test="hamed_rao",',
        '    alpha=0.05,',
        ')',
        '',
        'sig_mask = mk["p"] < 0.05',
        'sen_slope_per_decade = mk["trend"] * 120.0'
      ].join('\n'),
      footEn: 'Supports original, hamed_rao, yue_wang, seasonal, correlated_seasonal, multivariate, regional, and partial tests on NumPy, xarray, and Dask.',
      footZh: '原生支持 original、hamed_rao、yue_wang、seasonal、multivariate、regional 与 partial 等 10 种 Mann–Kendall 检验及 Theil–Sen 斜率估计。'
    },
    plot: {
      code: [
        'import cartopy.crs as ccrs',
        'import matplotlib.pyplot as plt',
        'from skyborn.plot import arrow_contour, arrow_contour_clabel, curly_vector, curly_vector_key, scatter',
        '',
        'fig = plt.figure(figsize=(10, 5.5))',
        'ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=180))',
        'ax.set_global()',
        '',
        'cv = curly_vector(ds, x="lon", y="lat", u="u_div", v="v_div", ax=ax,',
        '    transform=ccrs.PlateCarree(), density=0.9, ref_magnitude=6.0, ref_length=0.1)',
        'curly_vector_key(cv, ax=ax, U=6.0, label="6 m s$^{-1}$", loc="upper right")',
        '',
        'cs = arrow_contour(ax, lon, lat, psi * 1e-6, levels=[-40, -20, 20, 40], transform=ccrs.PlateCarree())',
        'arrow_contour_clabel(cs, inline=True, fontsize=8)',
        'scatter(ax, lon, lat, where=sig_mask, density=2.0, s=4, c="0.2", transform=ccrs.PlateCarree())'
      ].join('\n'),
      footEn: 'Combines Rust-traced curly vectors, directional streamfunction contours, and display-space-thinned significance stippling.',
      footZh: '将 Rust 加速弯曲矢量、带箭头流函数等值线与屏幕等距显著性打点集成于同一套 Cartopy 出版级接口。'
    },
    interp: {
      code: [
        'import xarray as xr',
        'from skyborn.gridfill import GridFillPlan, SphericalPlan',
        'from skyborn.gridfill.xarray import gridfill',
        'from skyborn.interp import Grid, ConservativeRegridder, interp_hybrid_to_pressure',
        '',
        '# Physically consistent spherical gap filling on xarray DataArray',
        'sst_filled = gridfill(sst_with_gaps, method="harmonic")',
        '',
        '# Conservative area-weighted regridding between regular grids',
        'src = Grid.from_degrees(lon_src, lat_src)',
        'dst = Grid.from_degrees(lon_dst, lat_dst)',
        'regridder = ConservativeRegridder(src, dst)',
        'precip_out = regridder.regrid_array(precip_in)',
        '',
        '# Hybrid-sigma to pressure interpolation (new_levels in Pa)',
        'temp_pl = interp_hybrid_to_pressure(temp_ml, ps, hyam, hybm, new_levels=[85000.0, 50000.0, 20000.0], lev_dim="lev")'
      ].join('\n'),
      footEn: 'Includes unified skyborn.gridfill (gridfill, gridfill_vector, GridFillPlan, SphericalPlan, and legacy fill), bilinear/conservative/nearest regridding, hybrid-pressure remapping, and WRF curvilinear helpers.',
      footZh: '涵盖统一 skyborn.gridfill（gridfill、gridfill_vector、GridFillPlan、SphericalPlan 与传统 fill）、双线性/守恒/最近邻重网格、模式混合层转气压层及 WRF 曲线网格插值。'
    },
    thermo: {
      code: [
        'from skyborn.calc import (',
        '    potential_intensity,',
        '    calculate_cape_cin,',
        '    baroc_growth_rate,',
        '    liang_causality,',
        ')',
        '',
        '# Tropical cyclone potential intensity (1.57M profiles/s on 2.5-deg global grids)',
        'pmin, vmax, ifl = potential_intensity(sst_k, psl_pa, p_mb, t_k, q_kgkg)',
        '',
        '# Eady-style baroclinic growth rate & Liang–Kleeman information flow causality',
        'sigma = baroc_growth_rate(u_prof, t_prof, p_mb, lat=45.0, solver_levels=45)',
        'res = liang_causality(x_series, y_series)',
        'T21, tau21 = res["T21"], res["tau21"]'
      ].join('\n'),
      footEn: 'All thermodynamic, growth-rate, and causality wrappers run over Pure-Rust _backend_rs with zero Fortran runtime dependencies.',
      footZh: '热力学诊断、斜压/正压增长率与 Liang 信息流因果检验全部由纯 Rust _backend_rs 加速，无需任何 Fortran 运行库。'
    }
  };

  var defaultTitle = document.title;

  var state = {
    lang: 'en',
    theme: document.documentElement.getAttribute('data-theme') || 'light',
    tab: 'spharm',
    stageIdx: 0,
    stagePaused: false,
    stageManuallyPaused: false,
    stageHoverPaused: false,
    stageFocusPaused: false,
    marqueeManuallyPaused: false,
    stageTimer: null,
    activeSectionIdx: 0
  };

  var SECTIONS = [];
  var desktopMQ = window.matchMedia ? window.matchMedia('(min-width: 1024px)') : null;
  var reducedMotionMQ = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  var isDraggingRuler = false;

  function collectSections() {
    var nodes = document.querySelectorAll('section[id][data-anchor-label]');
    var list = [];
    for (var i = 0; i < nodes.length; i++) {
      list.push({
        id: nodes[i].id,
        en: nodes[i].getAttribute('data-anchor-label') || nodes[i].id.toUpperCase(),
        zh: nodes[i].getAttribute('data-anchor-label-zh') || nodes[i].getAttribute('data-anchor-label') || nodes[i].id.toUpperCase()
      });
    }
    SECTIONS = list;
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightPython(src) {
    return src
      .split('\n')
      .map(function (line) {
        var commentIdx = -1;
        var inQuote = false;
        var quoteChar = '';
        for (var i = 0; i < line.length; i++) {
          var ch = line[i];
          if (inQuote) {
            if (ch === quoteChar && line[i - 1] !== '\\') {
              inQuote = false;
            }
          } else {
            if (ch === '"' || ch === "'") {
              inQuote = true;
              quoteChar = ch;
            } else if (ch === '#') {
              commentIdx = i;
              break;
            }
          }
        }
        var codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
        var cmtPart = commentIdx >= 0 ? line.slice(commentIdx) : '';

        var html = escapeHtml(codePart)
          .replace(/(&quot;|")([^"]*?)(\1)|'([^']*?)'/g, function (m) {
            return '<span class="syn-str">' + m + '</span>';
          })
          .replace(/\b(import|from|as|for|in|if|True|False|None)\b/g, '<span class="syn-kw">$1</span>')
          .replace(/\b(VectorWind|SpharmTransform|Spharmt|Grid|ConservativeRegridder|BilinearRegridder|NearestRegridder|AttributionModel|mann_kendall_xarray|potential_intensity|calculate_cape_cin|baroc_growth_rate|liang_causality|curly_vector|curly_vector_key|arrow_contour|arrow_contour_clabel|scatter|fill|interp_hybrid_to_pressure|grdtospec|spectogrd|sfvp|helmholtz|rossbywavesource|from_degrees|regrid_array|regrid_dataset|open_dataset)\b/g, '<span class="syn-fn">$1</span>');

        if (cmtPart) {
          html += '<span class="syn-cmt">' + escapeHtml(cmtPart) + '</span>';
        }
        return html;
      })
      .join('\n');
  }

  function getSavedLang() {
    try {
      var saved = localStorage.getItem('skyborn-lang');
      if (saved === 'en' || saved === 'zh') {
        return saved;
      }
    } catch (e) {}
    return 'en';
  }

  var statusAnnounceTimer = 0;

  function getStatusRegion() {
    var region = document.getElementById('sr-status');
    if (!region && document.body) {
      region = document.createElement('div');
      region.id = 'sr-status';
      region.setAttribute('role', 'status');
      region.setAttribute('aria-live', 'polite');
      region.setAttribute('aria-atomic', 'true');
      region.className = 'sr-only';
      document.body.appendChild(region);
    }
    return region;
  }

  function announceStatus(message) {
    if (!message) {
      return;
    }
    var region = getStatusRegion();
    if (!region) {
      return;
    }
    region.setAttribute('lang', state.lang === 'zh' ? 'zh-CN' : 'en');
    window.clearTimeout(statusAnnounceTimer);
    region.textContent = '';
    statusAnnounceTimer = window.setTimeout(function () {
      region.textContent = message;
    }, 20);
  }

  function syncTablistState(tablistEl, panelEl, activeIdx) {
    if (!tablistEl) {
      return;
    }
    var tabs = tablistEl.querySelectorAll('[role="tab"]');
    if (tabs.length === 0) {
      return;
    }
    var clampedIdx = activeIdx >= 0 && activeIdx < tabs.length ? activeIdx : 0;
    for (var i = 0; i < tabs.length; i++) {
      var isActive = i === clampedIdx;
      tabs[i].classList.toggle('is-active', isActive);
      tabs[i].setAttribute('aria-selected', isActive ? 'true' : 'false');
      tabs[i].setAttribute('tabindex', isActive ? '0' : '-1');
    }
    if (panelEl && tabs[clampedIdx] && tabs[clampedIdx].id) {
      panelEl.setAttribute('aria-labelledby', tabs[clampedIdx].id);
    }
  }

  function initTablist(tablistEl, panelEl, onSelect) {
    if (!tablistEl) {
      return null;
    }
    var tabs = tablistEl.querySelectorAll('[role="tab"]');
    if (tabs.length === 0) {
      return null;
    }

    function activate(idx, moveFocus) {
      var targetIdx = ((idx % tabs.length) + tabs.length) % tabs.length;
      syncTablistState(tablistEl, panelEl, targetIdx);
      if (moveFocus) {
        tabs[targetIdx].focus();
      }
      if (typeof onSelect === 'function') {
        onSelect(tabs[targetIdx], targetIdx, Boolean(moveFocus));
      }
    }

    for (var i = 0; i < tabs.length; i++) {
      (function (idx) {
        tabs[idx].addEventListener('click', function () {
          activate(idx, false);
        });
      })(i);
    }

    tablistEl.addEventListener('keydown', function (e) {
      var currentTab = e.target && e.target.closest ? e.target.closest('[role="tab"]') : e.target;
      var currentIdx = Array.prototype.indexOf.call(tabs, currentTab);
      if (currentIdx === -1) {
        return;
      }

      var nextIdx = -1;
      if (e.key === 'ArrowRight') {
        nextIdx = currentIdx + 1;
      } else if (e.key === 'ArrowLeft') {
        nextIdx = currentIdx - 1;
      } else if (e.key === 'Home') {
        nextIdx = 0;
      } else if (e.key === 'End') {
        nextIdx = tabs.length - 1;
      } else {
        return;
      }

      e.preventDefault();
      activate(nextIdx, true);
    });

    return {
      sync: function (idx) {
        syncTablistState(tablistEl, panelEl, idx);
      }
    };
  }

  function syncThemeToggleA11y() {
    var themeToggle = document.getElementById('theme-toggle');
    if (!themeToggle) {
      return;
    }
    var isDark = state.theme === 'dark';
    var dict = I18N[state.lang] || I18N.en;
    var label = isDark
      ? (dict['aria.themeToLight'] || 'Switch to light theme')
      : (dict['aria.themeToDark'] || 'Switch to dark theme');
    themeToggle.setAttribute('aria-pressed', isDark ? 'true' : 'false');
    themeToggle.setAttribute('aria-label', label);
    themeToggle.setAttribute('title', label);
  }

  function applyTheme(theme) {
    state.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', state.theme);
    try {
      localStorage.setItem('skyborn-theme', state.theme);
    } catch (e) {}

    var isDark = state.theme === 'dark';

    var archPlate = document.getElementById('arch-plate');
    if (archPlate) {
      archPlate.src = isDark ? 'assets/architecture-dark.svg' : 'assets/architecture.svg';
    }

    var benchPlate = document.getElementById('bench-plate');
    if (benchPlate) {
      benchPlate.src = isDark ? 'assets/benchmarks-dark.svg?v=0.5.2' : 'assets/benchmarks.svg?v=0.5.2';
    }

    var icon = document.getElementById('theme-icon');
    if (icon) {
      icon.textContent = isDark ? '☀' : '◐';
    }

    syncThemeToggleA11y();
  }

  function renderMarquee() {
    var track = document.getElementById('marquee-track');
    if (!track) {
      return;
    }
    var items = MARQUEE_ITEMS[state.lang] || MARQUEE_ITEMS.en;
    var itemsHtml = '';
    for (var i = 0; i < items.length; i++) {
      itemsHtml += '<span>' + escapeHtml(items[i]) + '</span><span class="marquee-sep" aria-hidden="true">/</span>';
    }
    track.innerHTML =
      '<div class="marquee-group">' + itemsHtml + '</div>' +
      '<div class="marquee-group" aria-hidden="true">' + itemsHtml + '</div>';
  }

  function syncMotionToggleButton(btn, isPaused, textPauseKey, textResumeKey, ariaPauseKey, ariaResumeKey) {
    if (!btn) {
      return;
    }
    var dict = I18N[state.lang] || I18N.en;
    var label = isPaused
      ? (dict[ariaResumeKey] || I18N.en[ariaResumeKey] || 'Resume')
      : (dict[ariaPauseKey] || I18N.en[ariaPauseKey] || 'Pause');
    var text = isPaused
      ? (dict[textResumeKey] || I18N.en[textResumeKey] || 'RESUME')
      : (dict[textPauseKey] || I18N.en[textPauseKey] || 'PAUSE');
    btn.setAttribute('aria-pressed', isPaused ? 'true' : 'false');
    btn.setAttribute('aria-label', label);
    btn.setAttribute('title', label);
    btn.classList.toggle('is-paused', isPaused);
    var iconEl = btn.querySelector('.motion-toggle__icon');
    if (iconEl) {
      iconEl.textContent = isPaused ? '▶' : '❚❚';
    }
    var textEl = btn.querySelector('.motion-toggle__text');
    if (textEl) {
      textEl.textContent = text;
    }
  }

  function setMarqueePaused(paused) {
    state.marqueeManuallyPaused = Boolean(paused);
    var band = document.getElementById('marquee-band') || document.querySelector('.marquee-band');
    if (band) {
      band.classList.toggle('is-paused', state.marqueeManuallyPaused);
    }
    syncMotionToggleButton(
      document.getElementById('marquee-toggle'),
      state.marqueeManuallyPaused,
      'marquee.pause',
      'marquee.resume',
      'aria.marqueePause',
      'aria.marqueeResume'
    );
  }

  function renderStage(idx, restartProgress) {
    var split = document.getElementById('stage-split');
    if (!split) {
      return;
    }
    state.stageIdx = idx;
    var key = STAGE_ORDER[idx] || STAGE_ORDER[0];
    var data = STAGE_PRESETS[key][state.lang];
    if (!data) {
      return;
    }

    split.innerHTML =
      '<div class="stage-pane stage-pane--term stage-animate">' +
        '<div class="stage-pane-label"><span>PYTHON</span><span>skyborn v0.5.4</span></div>' +
        '<pre class="stage-cmd"><code>' + highlightPython(data.cmd) + '</code></pre>' +
        '<pre class="stage-out"><code>' + escapeHtml(data.out) + '</code></pre>' +
      '</div>' +
      '<div class="stage-pane stage-animate">' +
        '<div class="stage-pane-label"><span>KERNEL TELEMETRY</span><span>' + escapeHtml(data.title) + '</span></div>' +
        '<div class="stage-canvas-sheet">' +
          '<div class="stage-metrics">' +
            '<div class="stage-metric-box"><span class="stage-metric-k">' + escapeHtml(data.m1k) + '</span><span class="stage-metric-v">' + escapeHtml(data.m1v) + '</span></div>' +
            '<div class="stage-metric-box"><span class="stage-metric-k">' + escapeHtml(data.m2k) + '</span><span class="stage-metric-v is-teal">' + escapeHtml(data.m2v) + '</span></div>' +
            '<div class="stage-metric-box"><span class="stage-metric-k">' + escapeHtml(data.m3k) + '</span><span class="stage-metric-v">' + escapeHtml(data.m3v) + '</span></div>' +
            '<div class="stage-metric-box"><span class="stage-metric-k">' + escapeHtml(data.m4k) + '</span><span class="stage-metric-v">' + escapeHtml(data.m4v) + '</span></div>' +
          '</div>' +
          '<div class="stage-note">' + escapeHtml(data.note) + '</div>' +
        '</div>' +
      '</div>';

    syncStageLanguageMetadata();

    var stageTablist = document.querySelector('#hero-stage [role="tablist"]');
    syncTablistState(stageTablist, split, idx);

    if (restartProgress !== false) {
      var bar = document.getElementById('stage-progress');
      if (bar) {
        bar.classList.remove('is-running');
        void bar.offsetWidth;
        if (!state.stagePaused) {
          bar.classList.add('is-running');
        }
      }
    }
  }

  function setStagePaused(paused, source) {
    if (source === 'manual') {
      state.stageManuallyPaused = Boolean(paused);
      if (!state.stageManuallyPaused) {
        state.stageHoverPaused = false;
        state.stageFocusPaused = false;
      }
    } else if (source === 'hover') {
      state.stageHoverPaused = Boolean(paused);
    } else if (source === 'focus') {
      state.stageFocusPaused = Boolean(paused);
    } else if (typeof paused === 'boolean') {
      state.stageManuallyPaused = paused;
    }

    var effectivePaused = Boolean(
      state.stageManuallyPaused || state.stageHoverPaused || state.stageFocusPaused
    );
    state.stagePaused = effectivePaused;

    var bar = document.getElementById('stage-progress');
    var status = document.getElementById('stage-status');
    var dict = I18N[state.lang] || I18N.en;
    if (bar) {
      bar.classList.toggle('is-paused', effectivePaused);
      if (!effectivePaused && !bar.classList.contains('is-running')) {
        void bar.offsetWidth;
        bar.classList.add('is-running');
      }
    }
    if (status && dict) {
      status.textContent = effectivePaused ? dict['stage.paused'] : dict['stage.auto'];
    }
    syncMotionToggleButton(
      document.getElementById('stage-toggle'),
      state.stageManuallyPaused,
      'stage.pause',
      'stage.resume',
      'aria.stagePause',
      'aria.stageResume'
    );
  }

  function startStageCycle() {
    var hasReducedMotion = Boolean(reducedMotionMQ && reducedMotionMQ.matches);
    setMarqueePaused(hasReducedMotion);

    if (reducedMotionMQ) {
      var handleReducedMotionChange = function (e) {
        if (e.matches) {
          setStagePaused(true, 'manual');
          setMarqueePaused(true);
        }
      };
      if (typeof reducedMotionMQ.addEventListener === 'function') {
        reducedMotionMQ.addEventListener('change', handleReducedMotionChange);
      } else if (typeof reducedMotionMQ.addListener === 'function') {
        reducedMotionMQ.addListener(handleReducedMotionChange);
      }
    }

    if (!document.getElementById('hero-stage')) {
      return;
    }
    if (state.stageTimer) {
      window.clearInterval(state.stageTimer);
    }
    setStagePaused(hasReducedMotion, 'manual');
    renderStage(state.stageIdx, true);
    state.stageTimer = window.setInterval(function () {
      if (state.stagePaused) {
        return;
      }
      renderStage((state.stageIdx + 1) % STAGE_ORDER.length, true);
    }, 6500);
  }

  function syncCopyCodeLabel(activeTab) {
    var copyCodeBtn = document.getElementById('copy-code-btn');
    if (!copyCodeBtn) {
      return;
    }
    var tabLabel = activeTab && activeTab.textContent ? activeTab.textContent.trim() : state.tab;
    var label = state.lang === 'zh'
      ? '复制 ' + tabLabel + ' 代码示例'
      : 'Copy ' + tabLabel + ' code example';
    copyCodeBtn.setAttribute('aria-label', label);
  }

  function renderCodeTab(tabName) {
    var display = document.getElementById('code-display');
    if (!display) {
      return;
    }
    if (!CODE_SNIPPETS[tabName]) {
      tabName = 'spharm';
    }
    state.tab = tabName;

    var codeTablist = document.querySelector('.code-tabs[role="tablist"]');
    var tabs = document.querySelectorAll('.code-tab[data-tab]');
    var activeIdx = 0;
    for (var i = 0; i < tabs.length; i++) {
      if (tabs[i].getAttribute('data-tab') === tabName) {
        activeIdx = i;
        break;
      }
    }
    syncTablistState(codeTablist, display, activeIdx);
    syncCopyCodeLabel(tabs[activeIdx]);

    var snippet = CODE_SNIPPETS[tabName];
    var foot = document.getElementById('code-foot');
    display.innerHTML = highlightPython(snippet.code);
    if (foot) {
      foot.textContent = state.lang === 'zh' ? snippet.footZh : snippet.footEn;
    }
    var pre = display.closest ? display.closest('.code-pre') : display.parentElement;
    if (pre) {
      syncScrollableRegion(pre);
    }
  }

  function hasZhPrimaryBody() {
    return document.documentElement.getAttribute('data-zh-body') === 'true';
  }

  function setDynamicLang(el, langCode) {
    if (!el || el.id === 'lang-en' || el.id === 'lang-zh') {
      return;
    }
    el.setAttribute('lang', langCode);
    el.setAttribute('data-dynamic-lang', 'true');
  }

  function clearDynamicLangs() {
    var dynamicNodes = document.querySelectorAll('[data-dynamic-lang]');
    for (var i = 0; i < dynamicNodes.length; i++) {
      dynamicNodes[i].removeAttribute('lang');
      dynamicNodes[i].removeAttribute('data-dynamic-lang');
    }
  }

  function syncStageLanguageMetadata() {
    var isZhPage = state.lang === 'zh' && hasZhPrimaryBody();
    var stageCmds = document.querySelectorAll('#stage-split pre.stage-cmd');
    for (var i = 0; i < stageCmds.length; i++) {
      if (isZhPage) {
        setDynamicLang(stageCmds[i], 'en');
      } else if (stageCmds[i].hasAttribute('data-dynamic-lang')) {
        stageCmds[i].removeAttribute('lang');
        stageCmds[i].removeAttribute('data-dynamic-lang');
      }
    }
  }

  function syncLanguageMetadata() {
    var isZh = state.lang === 'zh';
    var zhBody = hasZhPrimaryBody();
    var isZhPage = isZh && zhBody;
    var dict = I18N[state.lang] || I18N.en;

    document.documentElement.lang = isZhPage ? 'zh-CN' : 'en';

    var titleKey = document.documentElement.getAttribute('data-title-key');
    if (isZhPage) {
      var zhTitle = (titleKey && dict[titleKey]) || document.documentElement.getAttribute('data-title-zh') || defaultTitle;
      document.title = zhTitle;
    } else {
      var enTitle = (titleKey && I18N.en[titleKey]) || document.documentElement.getAttribute('data-title-en') || defaultTitle;
      document.title = enTitle;
    }

    clearDynamicLangs();

    if (isZh && !zhBody) {
      var chromeSelectors = ['header.topbar', 'footer.site-footer', '#ruler-labels'];
      for (var c = 0; c < chromeSelectors.length; c++) {
        var chromeEl = document.querySelector(chromeSelectors[c]);
        if (chromeEl) {
          setDynamicLang(chromeEl, 'zh-CN');
        }
      }

      var untranslatedChrome = document.querySelectorAll(
        'header.topbar .github-cta:not([data-i18n]):not([data-zh]), footer.site-footer a:not([data-i18n]):not([data-zh])'
      );
      for (var u = 0; u < untranslatedChrome.length; u++) {
        if (!untranslatedChrome[u].querySelector('[data-i18n], [data-zh]')) {
          setDynamicLang(untranslatedChrome[u], 'en');
        }
      }

      var introContainers = document.querySelectorAll('main .eyebrow-bar, main .section-head');
      for (var k = 0; k < introContainers.length; k++) {
        if (introContainers[k].querySelector('[data-i18n], [data-en][data-zh]')) {
          setDynamicLang(introContainers[k], 'zh-CN');
        }
      }

      var nbCopyBtns = document.querySelectorAll('main .nb-copy-btn[data-i18n]');
      for (var b = 0; b < nbCopyBtns.length; b++) {
        setDynamicLang(nbCopyBtns[b], 'zh-CN');
      }

      var apiLocalizedContainers = document.querySelectorAll('main .api-search-group, main #api-empty-state');
      for (var a = 0; a < apiLocalizedContainers.length; a++) {
        setDynamicLang(apiLocalizedContainers[a], 'zh-CN');
      }
    } else if (isZhPage) {
      var englishContainers = document.querySelectorAll(
        'main pre:not(.stage-out), #install-cmd, main .data-table tbody, main .spec-list, main .cell-link:not([data-i18n]):not([data-zh]), header.topbar .github-cta:not([data-i18n]):not([data-zh]), footer.site-footer a:not([data-i18n]):not([data-zh])'
      );
      for (var e = 0; e < englishContainers.length; e++) {
        if (!englishContainers[e].querySelector('[data-i18n], [data-zh]')) {
          setDynamicLang(englishContainers[e], 'en');
        }
      }

      var mainSections = document.querySelectorAll('main section');
      for (var s = 0; s < mainSections.length; s++) {
        if (!mainSections[s].querySelector('[data-i18n], [data-en][data-zh]')) {
          setDynamicLang(mainSections[s], 'en');
        }
      }
    }

    syncStageLanguageMetadata();

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn && zhBtn) {
      enBtn.classList.toggle('is-active', !isZh);
      zhBtn.classList.toggle('is-active', isZh);
      enBtn.setAttribute('aria-pressed', !isZh ? 'true' : 'false');
      zhBtn.setAttribute('aria-pressed', isZh ? 'true' : 'false');
    }

    var navToggle = document.getElementById('nav-toggle');
    if (navToggle && dict['nav.menu']) {
      navToggle.setAttribute('aria-label', dict['nav.menu']);
    }

    var brandLink = document.querySelector('header.topbar .brand-cell');
    if (brandLink && dict['aria.home']) {
      brandLink.setAttribute('aria-label', dict['aria.home']);
    }

    var primaryNav = document.querySelector('header.topbar .topbar-nav');
    if (primaryNav && dict['aria.primaryNav']) {
      primaryNav.setAttribute('aria-label', dict['aria.primaryNav']);
    }

    var langGroup = document.querySelector('header.topbar .seg-group');
    if (langGroup && dict['aria.langSwitcher']) {
      langGroup.setAttribute('aria-label', dict['aria.langSwitcher']);
    }

    syncThemeToggleA11y();

    var copyInstallBtn = document.getElementById('copy-install-btn');
    if (copyInstallBtn && dict['aria.copyInstall']) {
      copyInstallBtn.setAttribute('aria-label', dict['aria.copyInstall']);
    }

    var copyAltBtn = document.getElementById('copy-alt-btn');
    if (copyAltBtn && dict['aria.copyAlt']) {
      copyAltBtn.setAttribute('aria-label', dict['aria.copyAlt']);
    }

    var allNbCopyBtns = document.querySelectorAll('.nb-copy-btn');
    for (var nbIdx = 0; nbIdx < allNbCopyBtns.length; nbIdx++) {
      var cellEl = allNbCopyBtns[nbIdx].closest ? allNbCopyBtns[nbIdx].closest('.nb-cell') : null;
      var tagEl = cellEl ? cellEl.querySelector('.nb-cell__tag') : null;
      var tagMatch = tagEl && tagEl.textContent ? tagEl.textContent.match(/\[(\d+)\]/) : null;
      var cellNum = tagMatch ? tagMatch[1] : String(nbIdx + 1);
      allNbCopyBtns[nbIdx].setAttribute(
        'aria-label',
        isZh ? ('复制第 ' + cellNum + ' 个 Python 代码块') : ('Copy Python code cell ' + cellNum)
      );
    }

    var statusRegion = document.getElementById('sr-status');
    if (statusRegion) {
      statusRegion.setAttribute('lang', isZh ? 'zh-CN' : 'en');
    }

    var heroStage = document.getElementById('hero-stage');
    if (heroStage && dict['aria.stageRegion']) {
      heroStage.setAttribute('aria-label', dict['aria.stageRegion']);
    }

    var marqueeBand = document.getElementById('marquee-band') || document.querySelector('.marquee-band');
    if (marqueeBand && dict['aria.marqueeRegion']) {
      marqueeBand.setAttribute('aria-label', dict['aria.marqueeRegion']);
    }

    var benchStrip = document.querySelector('.bench-strip');
    if (benchStrip && dict['aria.benchRegion']) {
      benchStrip.setAttribute('aria-label', dict['aria.benchRegion']);
    }

    var rulerLabels = document.getElementById('ruler-labels');
    if (rulerLabels && dict['aria.sectionShortcuts']) {
      rulerLabels.setAttribute('aria-label', dict['aria.sectionShortcuts']);
    }

    var scrollRuler = document.getElementById('scroll-ruler');
    if (scrollRuler) {
      var rulerLabel = isZhPage ? dict['aria.scrollRuler'] : I18N.en['aria.scrollRuler'];
      if (rulerLabel) {
        scrollRuler.setAttribute('aria-label', rulerLabel);
      }
      var rulerAside = scrollRuler.closest('aside');
      if (rulerAside) {
        var asideLabel = isZhPage ? dict['aria.pageNavAside'] : I18N.en['aria.pageNavAside'];
        if (asideLabel) {
          rulerAside.setAttribute('aria-label', asideLabel);
        }
      }
    }
  }

  function applyLanguage(lang) {
    state.lang = lang === 'zh' ? 'zh' : 'en';
    try {
      localStorage.setItem('skyborn-lang', state.lang);
    } catch (e) {}

    var nodes = document.querySelectorAll('[data-i18n]');
    var dict = I18N[state.lang];
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute('data-i18n');
      if (dict[key] !== undefined) {
        nodes[i].innerHTML = dict[key];
      }
    }

    var zhNodes = document.querySelectorAll('[data-en][data-zh]');
    for (var j = 0; j < zhNodes.length; j++) {
      var localizedText = state.lang === 'zh'
        ? zhNodes[j].getAttribute('data-zh')
        : zhNodes[j].getAttribute('data-en');
      var titleLink = zhNodes[j].querySelector('a.tut-title-link');
      if (titleLink) {
        titleLink.innerHTML = localizedText;
      } else {
        zhNodes[j].innerHTML = localizedText;
      }
    }

    var placeholderNodes = document.querySelectorAll('[data-i18n-placeholder]');
    for (var p = 0; p < placeholderNodes.length; p++) {
      var placeholderKey = placeholderNodes[p].getAttribute('data-i18n-placeholder');
      if (dict[placeholderKey] !== undefined) {
        placeholderNodes[p].setAttribute('placeholder', dict[placeholderKey]);
      }
    }

    var ariaNodes = document.querySelectorAll('[data-i18n-aria-label]');
    for (var a = 0; a < ariaNodes.length; a++) {
      var ariaKey = ariaNodes[a].getAttribute('data-i18n-aria-label');
      if (dict[ariaKey] !== undefined) {
        ariaNodes[a].setAttribute('aria-label', dict[ariaKey]);
      }
    }

    renderMarquee();
    setMarqueePaused(state.marqueeManuallyPaused);
    renderStage(state.stageIdx, false);
    setStagePaused();
    renderCodeTab(state.tab);
    updateApiUiLanguage();
    updateRulerLabelsLanguage();
    syncLanguageMetadata();
  }

  function copyWithFeedback(btn, text) {
    if (!btn || !text) {
      return;
    }
    var orig = I18N[state.lang]['btn.copy'];
    var copied = I18N[state.lang]['btn.copied'];
    function flash() {
      btn.textContent = copied;
      announceStatus((I18N[state.lang] && I18N[state.lang]['status.copied']) || 'Copied to clipboard');
      window.setTimeout(function () {
        btn.textContent = I18N[state.lang]['btn.copy'] || orig;
      }, 1400);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(flash, flash);
    } else {
      flash();
    }
  }

  /* ========================================================================
     Interactive Right-Hand Vertical Scroll Ruler
     ======================================================================== */

  var rulerState = {
    normalPxPerPct: 64,
    currentPxPerPct: 64,
    targetPxPerPct: 64,
    pad: 14,
    topbarH: 48,
    zoomRaf: 0,
    scrollIdleTimer: 0,
    isScrubbing: false,
    activePointerId: null,
    digits: [],
    sectionMarks: [],
    anchorBtns: []
  };

  function getMaxScroll() {
    return Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  }

  function buildOdometer() {
    var odo = document.getElementById('ruler-odometer');
    if (!odo) {
      return;
    }
    odo.innerHTML = '';
    rulerState.digits = [];

    for (var col = 0; col < 3; col++) {
      var box = document.createElement('span');
      box.className = 'odo-digit';
      var strip = document.createElement('span');
      strip.className = 'odo-strip';
      for (var n = 0; n <= 9; n++) {
        var cell = document.createElement('span');
        cell.textContent = String(n);
        strip.appendChild(cell);
      }
      box.appendChild(strip);
      odo.appendChild(box);
      rulerState.digits.push(strip);
    }

    var pct = document.createElement('span');
    pct.textContent = '%';
    odo.appendChild(pct);
  }

  function setOdometer(pctInt) {
    var clamped = Math.max(0, Math.min(100, pctInt));
    var str = String(clamped).padStart(3, '0');
    for (var i = 0; i < 3; i++) {
      var digit = parseInt(str[i], 10);
      if (rulerState.digits[i]) {
        rulerState.digits[i].style.transform = 'translateY(' + (-digit * 10) + '%)';
      }
    }
  }

  function buildRulerTape() {
    var tape = document.getElementById('ruler-tape');
    if (!tape) {
      return;
    }
    tape.innerHTML = '';
    rulerState.sectionMarks = [];

    tape.style.setProperty('--ruler-step', rulerState.currentPxPerPct.toFixed(3) + 'px');
    tape.style.height = (100 * rulerState.currentPxPerPct + 40) + 'px';

    for (var i = 0; i <= 100; i++) {
      var isMajor = i % 5 === 0;
      var tick = document.createElement('div');
      tick.className = 'ruler-tick ' + (isMajor ? 'ruler-tick--major' : 'ruler-tick--minor');
      tick.setAttribute('aria-hidden', 'true');
      tick.style.setProperty('--i', String(i));

      if (isMajor) {
        var num = document.createElement('span');
        num.className = 'ruler-tick-num';
        num.setAttribute('aria-hidden', 'true');
        num.textContent = String(i);
        tick.appendChild(num);
      }
      tape.appendChild(tick);
    }

    for (var s = 0; s < SECTIONS.length; s++) {
      var mark = document.createElement('div');
      mark.className = 'ruler-section-mark';
      mark.setAttribute('aria-hidden', 'true');
      tape.appendChild(mark);
      rulerState.sectionMarks.push(mark);
    }
  }

  function buildRulerLabels() {
    var container = document.getElementById('ruler-labels');
    if (!container || SECTIONS.length === 0) {
      return;
    }
    container.innerHTML = '';
    rulerState.anchorBtns = [];

    for (var i = 0; i < SECTIONS.length; i++) {
      (function (idx, sec) {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ruler-anchor';
        btn.setAttribute('data-section-target', sec.id);
        btn.textContent = state.lang === 'zh' ? sec.zh : sec.en;
        var suppressNextClick = false;
        btn.addEventListener('click', function () {
          if (suppressNextClick) {
            suppressNextClick = false;
            return;
          }
          var target = document.getElementById(sec.id);
          if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
        });
        btn.addEventListener('pointerdown', function (e) {
          if (e.button !== 0) {
            return;
          }
          e.preventDefault();
          suppressNextClick = false;
          var startY = e.clientY;
          var promoted = false;
          var rulerEl = document.getElementById('scroll-ruler');
          var holdTimer = window.setTimeout(function () {
            promoted = true;
            enterScrubMode(e.pointerId, rulerEl || btn);
            scrollFromPointer(startY);
          }, 180);

          function onMove(ev) {
            if (!promoted && Math.abs(ev.clientY - startY) >= 5) {
              promoted = true;
              window.clearTimeout(holdTimer);
              enterScrubMode(ev.pointerId, rulerEl || btn);
            }
            if (promoted) {
              scrollFromPointer(ev.clientY);
            }
          }

          function onEnd() {
            window.clearTimeout(holdTimer);
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onEnd);
            window.removeEventListener('pointercancel', onEnd);
            if (promoted) {
              suppressNextClick = true;
              exitScrubMode(rulerEl || btn);
              window.setTimeout(function () {
                suppressNextClick = false;
              }, 0);
            }
          }

          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onEnd);
          window.addEventListener('pointercancel', onEnd);
        });
        container.appendChild(btn);
        rulerState.anchorBtns.push(btn);
      })(i, SECTIONS[i]);
    }
  }

  function updateRulerLabelsLanguage() {
    for (var i = 0; i < rulerState.anchorBtns.length; i++) {
      if (SECTIONS[i]) {
        rulerState.anchorBtns[i].textContent = state.lang === 'zh' ? SECTIONS[i].zh : SECTIONS[i].en;
      }
    }
  }

  function updateSectionMarks() {
    if (SECTIONS.length === 0) {
      return;
    }
    var topbarEl = document.querySelector('.topbar');
    if (topbarEl && topbarEl.offsetHeight) {
      rulerState.topbarH = topbarEl.offsetHeight;
    }
    var maxScroll = getMaxScroll();
    var track = document.getElementById('ruler-track');
    var H = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    var pad = rulerState.pad;
    var usable = Math.max(1, H - 2 * pad);
    var trackTop = rulerState.topbarH;

    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      if (!el) {
        continue;
      }
      var isHidden = el.classList.contains('is-hidden');
      if (rulerState.sectionMarks[i]) {
        rulerState.sectionMarks[i].classList.toggle('is-hidden', isHidden);
      }
      if (rulerState.anchorBtns[i]) {
        rulerState.anchorBtns[i].classList.toggle('is-hidden', isHidden);
      }
      if (isHidden) {
        continue;
      }
      var pct = Math.max(0, Math.min(1, (el.offsetTop - 96) / maxScroll));
      if (rulerState.sectionMarks[i]) {
        rulerState.sectionMarks[i].style.top = (pct * 100 * rulerState.currentPxPerPct).toFixed(1) + 'px';
      }
      if (rulerState.anchorBtns[i]) {
        rulerState.anchorBtns[i].style.setProperty('--scrub-y', (trackTop + pad + pct * usable).toFixed(1) + 'px');
      }
    }
  }

  function updateActiveSection() {
    if (SECTIONS.length === 0) {
      return;
    }
    var marker = window.scrollY + 180;
    var activeIdx = 0;
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      if (el && !el.classList.contains('is-hidden') && el.offsetTop <= marker) {
        activeIdx = i;
      }
    }
    state.activeSectionIdx = activeIdx;

    var navLinks = document.querySelectorAll('.nav-link[data-section]');
    for (var n = 0; n < navLinks.length; n++) {
      var isMatch = navLinks[n].getAttribute('data-section') === SECTIONS[activeIdx].id;
      navLinks[n].classList.toggle('is-active', isMatch);
      if (isMatch) {
        navLinks[n].setAttribute('aria-current', 'location');
      } else {
        navLinks[n].removeAttribute('aria-current');
      }
    }

    for (var b = 0; b < rulerState.anchorBtns.length; b++) {
      var btn = rulerState.anchorBtns[b];
      var isActive = b === activeIdx;
      btn.classList.toggle('is-active', isActive);
      btn.classList.toggle('is-split-bottom', b === activeIdx + 1);
      if (isActive) {
        btn.setAttribute('aria-current', 'location');
      } else {
        btn.removeAttribute('aria-current');
      }
    }
  }

  function getOverviewPxPerPct() {
    var track = document.getElementById('ruler-track');
    var H = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    return Math.max(2, (H - 2 * rulerState.pad) / 100);
  }

  function stepRulerZoom() {
    rulerState.zoomRaf = 0;
    rulerState.targetPxPerPct = rulerState.isScrubbing ? getOverviewPxPerPct() : rulerState.normalPxPerPct;
    var diff = rulerState.targetPxPerPct - rulerState.currentPxPerPct;
    if (Math.abs(diff) < 0.08) {
      rulerState.currentPxPerPct = rulerState.targetPxPerPct;
    } else {
      rulerState.currentPxPerPct += diff * 0.42;
      rulerState.zoomRaf = window.requestAnimationFrame(stepRulerZoom);
    }
    updateRuler();
  }

  function enterScrubMode(pointerId, captureTarget) {
    if (!rulerState.isScrubbing) {
      rulerState.isScrubbing = true;
      isDraggingRuler = true;
      document.documentElement.setAttribute('data-ruler-scrub', 'on');
      updateSectionMarks();
    }
    if (pointerId !== undefined && captureTarget && captureTarget.setPointerCapture) {
      rulerState.activePointerId = pointerId;
      try { captureTarget.setPointerCapture(pointerId); } catch (err) {}
    }
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepRulerZoom);
    }
  }

  function exitScrubMode(captureTarget) {
    if (!rulerState.isScrubbing && !isDraggingRuler) {
      return;
    }
    rulerState.isScrubbing = false;
    isDraggingRuler = false;
    document.documentElement.removeAttribute('data-ruler-scrub');
    window.clearTimeout(rulerState.scrollIdleTimer);
    document.documentElement.removeAttribute('data-ruler-scrolling');
    if (rulerState.activePointerId !== null && captureTarget && captureTarget.releasePointerCapture) {
      try { captureTarget.releasePointerCapture(rulerState.activePointerId); } catch (err) {}
    }
    rulerState.activePointerId = null;
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepRulerZoom);
    }
  }

  function updateRuler() {
    var isDesktop = desktopMQ ? desktopMQ.matches : window.innerWidth >= 1024;
    document.documentElement.setAttribute('data-ruler', isDesktop ? 'on' : 'off');
    if (!isDesktop) {
      updateActiveSection();
      return;
    }

    var track = document.getElementById('ruler-track');
    var tape = document.getElementById('ruler-tape');
    var needle = document.getElementById('ruler-needle');
    var scrubBar = document.getElementById('ruler-scrub-bar');
    var band = document.getElementById('ruler-viewport-band');
    var rulerEl = document.getElementById('scroll-ruler');
    if (!track || !tape || !needle || !band || !rulerEl) {
      updateActiveSection();
      return;
    }

    var H = track.clientHeight || 600;
    var pad = rulerState.pad;
    var usable = Math.max(1, H - 2 * pad);
    var maxScroll = getMaxScroll();
    var progress = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    var pxPerPct = rulerState.currentPxPerPct;
    var needleY = pad + progress * usable;
    var tapeY = needleY - progress * 100 * pxPerPct;

    tape.style.setProperty('--ruler-step', pxPerPct.toFixed(3) + 'px');
    tape.style.height = (100 * pxPerPct + 40).toFixed(1) + 'px';
    tape.style.transform = 'translateY(' + tapeY.toFixed(2) + 'px)';

    if (scrubBar) {
      scrubBar.style.top = needleY.toFixed(2) + 'px';
    }
    needle.style.top = (needleY + (rulerState.isScrubbing ? 2 : 0)).toFixed(2) + 'px';

    var docH = Math.max(window.innerHeight, document.documentElement.scrollHeight);
    var bandH = Math.max(22, Math.min(H * 0.45, (window.innerHeight / docH) * (100 * pxPerPct)));
    var bandTop = rulerState.isScrubbing
      ? pad + (window.scrollY / docH) * (100 * pxPerPct)
      : Math.max(0, Math.min(H - bandH, needleY - bandH * 0.5));
    bandTop = Math.max(0, Math.min(H - bandH, bandTop));
    band.style.top = bandTop.toFixed(1) + 'px';
    band.style.height = bandH.toFixed(1) + 'px';

    var pctInt = Math.round(progress * 100);
    setOdometer(pctInt);
    rulerEl.setAttribute('aria-valuenow', String(pctInt));

    updateActiveSection();
  }

  function scrollFromPointer(clientY) {
    var track = document.getElementById('ruler-track');
    if (!track) {
      return;
    }
    var rect = track.getBoundingClientRect();
    var pad = rulerState.pad;
    var usable = Math.max(1, rect.height - 2 * pad);
    var rel = Math.max(0, Math.min(1, (clientY - rect.top - pad) / usable));
    window.scrollTo({ top: rel * getMaxScroll(), behavior: 'auto' });
    updateRuler();
  }

  function bindRulerEvents() {
    var rulerEl = document.getElementById('scroll-ruler');
    if (!rulerEl) {
      return;
    }
    rulerEl.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) {
        return;
      }
      e.preventDefault();
      enterScrubMode(e.pointerId, rulerEl);
      scrollFromPointer(e.clientY);
    });
    rulerEl.addEventListener('pointermove', function (e) {
      if (isDraggingRuler) {
        scrollFromPointer(e.clientY);
      }
    });
    function stopDrag() {
      exitScrubMode(rulerEl);
    }
    rulerEl.addEventListener('pointerup', stopDrag);
    rulerEl.addEventListener('pointercancel', stopDrag);
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('blur', stopDrag);
    rulerEl.addEventListener('keydown', function (e) {
      var maxScroll = getMaxScroll();
      var smallStep = Math.max(80, Math.round(window.innerHeight * 0.15), Math.ceil(maxScroll * 0.02));
      var pageStep = Math.max(Math.round(window.innerHeight * 0.85), Math.ceil(maxScroll * 0.1));
      var targetTop = null;

      if (e.key === 'ArrowUp') {
        targetTop = window.scrollY - smallStep;
      } else if (e.key === 'ArrowDown') {
        targetTop = window.scrollY + smallStep;
      } else if (e.key === 'PageUp') {
        targetTop = window.scrollY - pageStep;
      } else if (e.key === 'PageDown') {
        targetTop = window.scrollY + pageStep;
      } else if (e.key === 'Home') {
        targetTop = 0;
      } else if (e.key === 'End') {
        targetTop = maxScroll;
      } else {
        return;
      }

      e.preventDefault();
      targetTop = Math.max(0, Math.min(maxScroll, targetTop));
      document.documentElement.setAttribute('data-ruler-scrolling', 'on');
      window.clearTimeout(rulerState.scrollIdleTimer);
      rulerState.scrollIdleTimer = window.setTimeout(function () {
        document.documentElement.removeAttribute('data-ruler-scrolling');
      }, 650);
      window.scrollTo({ top: targetTop, behavior: 'instant' });
      updateRuler();
    });
  }

  var SCROLLABLE_SELECTOR =
    '.code-pre, .install-alt__pre, .nb-out, .table-wrap, .param-table-wrap';
  var scrollableObserver = null;

  function getScrollableRegionLabel(el) {
    if (!el) {
      return 'Scrollable region';
    }
    if (el.classList.contains('table-wrap') || el.classList.contains('param-table-wrap')) {
      var caption = el.querySelector('caption');
      if (caption && caption.textContent && caption.textContent.trim()) {
        return caption.textContent.trim();
      }
      var entry = el.closest ? el.closest('.api-entry') : null;
      var entryName = entry ? entry.querySelector('.api-entry__name') : null;
      if (entryName && entryName.textContent && entryName.textContent.trim()) {
        return entryName.textContent.trim() + ' parameters';
      }
      return el.classList.contains('param-table-wrap')
        ? 'Scrollable parameter table'
        : 'Scrollable data table';
    }
    if (el.classList.contains('install-alt__pre')) {
      var installAlt = el.closest ? el.closest('.install-alt') : null;
      var altLabel = installAlt ? installAlt.querySelector('.install-alt__bar .hud-label') : null;
      if (altLabel && altLabel.textContent && altLabel.textContent.trim()) {
        return altLabel.textContent.trim();
      }
      return 'Scrollable installation commands';
    }
    if (el.classList.contains('nb-out')) {
      var outCell = el.closest ? el.closest('.nb-cell') : null;
      var outTag = outCell ? outCell.querySelector('.nb-cell__tag') : null;
      if (outTag && outTag.textContent && outTag.textContent.trim()) {
        return 'Code output: ' + outTag.textContent.trim();
      }
      return 'Scrollable code output';
    }
    if (el.classList.contains('code-pre')) {
      var nbCell = el.closest ? el.closest('.nb-cell') : null;
      var nbTag = nbCell ? nbCell.querySelector('.nb-cell__tag') : null;
      if (nbTag && nbTag.textContent && nbTag.textContent.trim()) {
        return 'Code block: ' + nbTag.textContent.trim();
      }
      var codeShell = el.closest ? el.closest('.code-shell') : null;
      var activeTab = codeShell ? codeShell.querySelector('.code-tab.is-active') : null;
      if (activeTab && activeTab.textContent && activeTab.textContent.trim()) {
        return 'Code example: ' + activeTab.textContent.trim();
      }
      return 'Scrollable code block';
    }
    return 'Scrollable region';
  }

  function clearScrollableAttrs(el) {
    el.removeAttribute('tabindex');
    el.removeAttribute('role');
    el.removeAttribute('aria-label');
    el.removeAttribute('data-pending-unfocusable');
  }

  function isScrollableOverflowing(el) {
    if (!el) {
      return false;
    }
    if (el.closest && el.closest('details:not([open])')) {
      return false;
    }
    return el.clientWidth > 0 && el.scrollWidth > el.clientWidth;
  }

  function handleDeferredUnfocusableBlur(e) {
    var el = e.currentTarget;
    el.removeEventListener('blur', handleDeferredUnfocusableBlur);
    if (el.getAttribute('data-pending-unfocusable') === 'true') {
      if (!isScrollableOverflowing(el)) {
        clearScrollableAttrs(el);
      } else {
        el.removeAttribute('data-pending-unfocusable');
      }
    }
  }

  function syncScrollableRegion(el) {
    if (!el) {
      return;
    }
    var overflows = isScrollableOverflowing(el);
    if (overflows) {
      if (el.getAttribute('data-pending-unfocusable') === 'true') {
        el.removeAttribute('data-pending-unfocusable');
        el.removeEventListener('blur', handleDeferredUnfocusableBlur);
      }
      el.setAttribute('tabindex', '0');
      el.setAttribute('role', 'region');
      el.setAttribute('aria-label', getScrollableRegionLabel(el));
    } else if (document.activeElement === el) {
      if (el.getAttribute('data-pending-unfocusable') !== 'true') {
        el.setAttribute('data-pending-unfocusable', 'true');
        el.addEventListener('blur', handleDeferredUnfocusableBlur);
      }
    } else {
      el.removeEventListener('blur', handleDeferredUnfocusableBlur);
      clearScrollableAttrs(el);
    }
  }

  function syncScrollableRegions(root) {
    var scope = root && root.querySelectorAll ? root : document;
    var nodes = scope.querySelectorAll(SCROLLABLE_SELECTOR);
    for (var i = 0; i < nodes.length; i++) {
      syncScrollableRegion(nodes[i]);
    }
  }

  function initScrollableRegions() {
    var nodes = document.querySelectorAll(SCROLLABLE_SELECTOR);
    if (nodes.length === 0) {
      return;
    }
    if (typeof ResizeObserver === 'function') {
      scrollableObserver = new ResizeObserver(function (entries) {
        for (var i = 0; i < entries.length; i++) {
          syncScrollableRegion(entries[i].target);
        }
      });
      for (var j = 0; j < nodes.length; j++) {
        scrollableObserver.observe(nodes[j]);
      }
    }
    syncScrollableRegions(document);
    if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === 'function') {
      document.fonts.ready.then(function () {
        syncScrollableRegions(document);
      });
    }
  }

  var apiUiState = {
    expanded: false,
    totalCount: 0,
    visibleCount: 0,
    hasQuery: false
  };

  function updateApiUiLanguage() {
    var dict = I18N[state.lang] || I18N.en;
    var toggleBtn = document.getElementById('api-expand-toggle');
    if (toggleBtn) {
      var key = apiUiState.expanded ? 'api.collapseAll' : 'api.expandAll';
      toggleBtn.setAttribute('data-i18n', key);
      toggleBtn.textContent = dict[key] || (apiUiState.expanded ? 'COLLAPSE ALL' : 'EXPAND ALL');
      toggleBtn.setAttribute('aria-expanded', apiUiState.expanded ? 'true' : 'false');
    }

    var statusEl = document.getElementById('api-filter-status');
    if (statusEl && apiUiState.totalCount > 0) {
      var tpl = apiUiState.hasQuery
        ? (dict['api.filterStatusMatch'] || 'SHOWING {visible} OF {total} SYMBOLS')
        : (dict['api.filterStatusAll'] || '{total} SYMBOLS');
      statusEl.textContent = tpl
        .replace('{visible}', String(apiUiState.visibleCount))
        .replace('{total}', String(apiUiState.totalCount));
    }

    var permBtns = document.querySelectorAll('.api-permalink-btn[data-permalink-name]');
    var ariaTpl = dict['api.copyLinkAria'] || 'Copy link to {name}';
    for (var i = 0; i < permBtns.length; i++) {
      var symName = permBtns[i].getAttribute('data-permalink-name') || '';
      permBtns[i].setAttribute('aria-label', ariaTpl.replace('{name}', symName));
    }
  }

  function copyPermalinkWithFeedback(btn, entryId) {
    if (!btn || !entryId) {
      return;
    }
    var baseUrl = window.location.href.split('#')[0];
    var fullUrl = baseUrl + '#' + entryId;
    try {
      if (window.history && window.history.replaceState) {
        window.history.replaceState(null, '', '#' + entryId);
      }
    } catch (e) {}

    var dict = I18N[state.lang] || I18N.en;
    var copiedLabel = dict['api.linkCopied'] || 'LINK COPIED';
    function flash() {
      btn.textContent = copiedLabel;
      btn.classList.add('is-copied');
      window.setTimeout(function () {
        var currDict = I18N[state.lang] || I18N.en;
        btn.textContent = currDict['api.copyLink'] || 'COPY LINK';
        btn.classList.remove('is-copied');
      }, 1400);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(fullUrl).then(flash, flash);
    } else {
      flash();
    }
  }

  function bindApiFilter() {
    var input = document.getElementById('api-filter');
    var toggleBtn = document.getElementById('api-expand-toggle');
    var entries = document.querySelectorAll('.api-entry');
    apiUiState.totalCount = entries.length;
    apiUiState.visibleCount = entries.length;
    apiUiState.hasQuery = false;

    for (var e = 0; e < entries.length; e++) {
      (function (entry) {
        entry.addEventListener('toggle', function () {
          syncScrollableRegions(entry);
          window.requestAnimationFrame(function () {
            syncScrollableRegions(entry);
          });
          updateSectionMarks();
          updateRuler();
        });
      })(entries[e]);
    }

    var permBtns = document.querySelectorAll('.api-permalink-btn[data-permalink-id]');
    for (var p = 0; p < permBtns.length; p++) {
      (function (btn) {
        btn.addEventListener('click', function (ev) {
          ev.preventDefault();
          ev.stopPropagation();
          copyPermalinkWithFeedback(btn, btn.getAttribute('data-permalink-id'));
        });
      })(permBtns[p]);
    }

    if (toggleBtn) {
      apiUiState.expanded = false;
      toggleBtn.setAttribute('aria-expanded', 'false');
      toggleBtn.addEventListener('click', function () {
        apiUiState.expanded = !apiUiState.expanded;
        for (var i = 0; i < entries.length; i++) {
          entries[i].open = apiUiState.expanded;
        }
        updateApiUiLanguage();
        syncScrollableRegions(document);
        window.requestAnimationFrame(function () {
          syncScrollableRegions(document);
        });
        updateSectionMarks();
        updateRuler();
      });
    }

    var emptyState = document.getElementById('api-empty-state');
    var clearBtn = document.getElementById('api-clear-filter');
    var filterAnnounceTimer = 0;

    function scheduleFilterAnnouncement(query, count) {
      window.clearTimeout(filterAnnounceTimer);
      filterAnnounceTimer = window.setTimeout(function () {
        var msg;
        if (state.lang === 'zh') {
          if (!query) {
            msg = '已显示全部 ' + count + ' 个 API 条目';
          } else if (count === 0) {
            msg = '未找到匹配的 API 条目';
          } else {
            msg = '找到 ' + count + ' 个匹配的 API 条目';
          }
        } else {
          if (!query) {
            msg = 'Showing all ' + count + ' API entries';
          } else if (count === 0) {
            msg = 'No matching API entries found';
          } else if (count === 1) {
            msg = '1 matching API entry found';
          } else {
            msg = count + ' matching API entries found';
          }
        }
        announceStatus(msg);
      }, 250);
    }

    function applyFilter() {
      var q = input ? input.value.trim().toLowerCase() : '';
      var cards = document.querySelectorAll('.api-card:not(#api-empty-state)');
      var visibleCards = 0;
      var visibleEntries = 0;
      for (var i = 0; i < cards.length; i++) {
        var cardEntries = cards[i].querySelectorAll('.api-entry');
        if (cardEntries.length === 0) {
          var cardText = cards[i].textContent.toLowerCase();
          var cardVisible = q === '' || cardText.indexOf(q) !== -1;
          cards[i].classList.toggle('is-hidden', !cardVisible);
          if (cardVisible) {
            visibleCards++;
          }
          continue;
        }
        var anyVisible = false;
        for (var j = 0; j < cardEntries.length; j++) {
          var ent = cardEntries[j];
          if (q === '') {
            ent.classList.remove('is-hidden');
            ent.open = ent.getAttribute('data-default-open') === 'true';
            anyVisible = true;
            visibleEntries++;
          } else {
            var match = ent.textContent.toLowerCase().indexOf(q) !== -1;
            ent.classList.toggle('is-hidden', !match);
            if (match) {
              ent.open = true;
              anyVisible = true;
              visibleEntries++;
            }
          }
        }
        cards[i].classList.toggle('is-hidden', !anyVisible);
        if (anyVisible) {
          visibleCards++;
        }
      }

      var sectionBands = document.querySelectorAll('section.section-band');
      for (var s = 0; s < sectionBands.length; s++) {
        var sec = sectionBands[s];
        var secCards = sec.querySelectorAll('.api-card:not(#api-empty-state)');
        if (secCards.length === 0) {
          continue;
        }
        var secHasVisible = false;
        for (var c = 0; c < secCards.length; c++) {
          if (!secCards[c].classList.contains('is-hidden')) {
            secHasVisible = true;
            break;
          }
        }
        sec.classList.toggle('is-hidden', !secHasVisible);
      }

      if (emptyState) {
        emptyState.hidden = !(q !== '' && visibleCards === 0);
      }
      apiUiState.hasQuery = q !== '';
      apiUiState.visibleCount = visibleEntries;
      updateApiUiLanguage();
      scheduleFilterAnnouncement(q, visibleEntries);
      syncScrollableRegions(document);
      updateSectionMarks();
      updateRuler();
    }

    function handleApiHashNavigation(scrollBehavior) {
      var rawHash = window.location.hash;
      if (!rawHash || rawHash.length < 2) {
        return;
      }
      var targetId = rawHash.slice(1);
      try {
        targetId = decodeURIComponent(targetId);
      } catch (err) {}
      var target = document.getElementById(targetId);
      if (!target) {
        return;
      }

      var enclosingCard = target.closest ? target.closest('.api-card') : null;
      var enclosingSec = target.closest ? target.closest('section.section-band') : null;
      var targetHidden = target.classList.contains('is-hidden') ||
        (enclosingCard && enclosingCard.classList.contains('is-hidden')) ||
        (enclosingSec && enclosingSec.classList.contains('is-hidden'));

      if (targetHidden && input && input.value.trim() !== '') {
        input.value = '';
        applyFilter();
      }

      if (target.classList.contains('api-entry')) {
        target.open = true;
      }

      syncScrollableRegions(target);
      updateSectionMarks();
      updateRuler();
      window.requestAnimationFrame(function () {
        target.scrollIntoView({ behavior: scrollBehavior || 'auto', block: 'start' });
        updateSectionMarks();
        updateRuler();
      });
    }

    updateApiUiLanguage();

    if (input) {
      input.addEventListener('input', applyFilter);
      input.addEventListener('search', applyFilter);
    }

    if (clearBtn && input) {
      clearBtn.addEventListener('click', function () {
        input.value = '';
        applyFilter();
        input.focus();
      });
    }

    if (entries.length > 0) {
      window.addEventListener('hashchange', function () {
        handleApiHashNavigation('smooth');
      });
      handleApiHashNavigation('instant');
    }
  }

  function initNavMenu() {
    var header = document.querySelector('header.topbar');
    if (!header) {
      return;
    }
    var nav = header.querySelector('.topbar-nav');
    var left = header.querySelector('.topbar-left');
    if (!nav || !left) {
      return;
    }

    if (!nav.id) {
      nav.id = 'primary-nav';
    }

    var toggleBtn = document.getElementById('nav-toggle');
    if (!toggleBtn) {
      toggleBtn = document.createElement('button');
      toggleBtn.type = 'button';
      toggleBtn.id = 'nav-toggle';
      toggleBtn.className = 'nav-toggle hud-label';
      toggleBtn.setAttribute('aria-controls', nav.id);
      toggleBtn.setAttribute('aria-expanded', 'false');
      toggleBtn.setAttribute('aria-label', I18N[state.lang]['nav.menu'] || 'Menu');
      toggleBtn.innerHTML =
        '<span class="nav-toggle__icon" aria-hidden="true"></span>' +
        '<span class="nav-toggle__label" data-i18n="nav.menu">' +
        escapeHtml(I18N[state.lang]['nav.menu'] || 'Menu') +
        '</span>';
      left.insertBefore(toggleBtn, nav);
    }

    document.documentElement.classList.add('nav-menu-ready');

    var isOpen = false;
    function setNavOpen(open) {
      isOpen = Boolean(open);
      toggleBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      nav.classList.toggle('is-open', isOpen);
      header.classList.toggle('is-menu-open', isOpen);
    }

    toggleBtn.addEventListener('click', function () {
      setNavOpen(!isOpen);
    });

    nav.addEventListener('click', function (e) {
      var link = e.target && e.target.closest ? e.target.closest('a.nav-link') : null;
      if (link && isOpen) {
        setNavOpen(false);
      }
    });

    document.addEventListener('click', function (e) {
      if (isOpen && !header.contains(e.target)) {
        setNavOpen(false);
      }
    });

    document.addEventListener('keydown', function (e) {
      if (isOpen && (e.key === 'Escape' || e.key === 'Esc')) {
        setNavOpen(false);
        toggleBtn.focus();
      }
    });

    var wideNavMQ = window.matchMedia ? window.matchMedia('(min-width: 681px)') : null;
    function handleViewportChange() {
      if (isOpen && ((wideNavMQ && wideNavMQ.matches) || window.innerWidth > 680)) {
        setNavOpen(false);
      }
    }
    if (wideNavMQ && wideNavMQ.addEventListener) {
      wideNavMQ.addEventListener('change', handleViewportChange);
    }
    window.addEventListener('resize', handleViewportChange, { passive: true });
  }

  function init() {
    collectSections();
    getStatusRegion();
    state.lang = getSavedLang();
    applyTheme(state.theme);
    buildOdometer();
    buildRulerTape();
    buildRulerLabels();
    initNavMenu();
    applyLanguage(state.lang);

    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        applyTheme(state.theme === 'dark' ? 'light' : 'dark');
      });
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn) {
      enBtn.addEventListener('click', function () { applyLanguage('en'); });
    }
    if (zhBtn) {
      zhBtn.addEventListener('click', function () { applyLanguage('zh'); });
    }

    var stageCard = document.getElementById('hero-stage');
    if (stageCard) {
      stageCard.addEventListener('mouseenter', function () {
        setStagePaused(true, 'hover');
      });
      stageCard.addEventListener('mouseleave', function () {
        setStagePaused(false, 'hover');
      });
      stageCard.addEventListener('focusin', function () {
        setStagePaused(true, 'focus');
      });
      stageCard.addEventListener('focusout', function (e) {
        if (e.relatedTarget && stageCard.contains(e.relatedTarget)) {
          return;
        }
        setStagePaused(false, 'focus');
      });
    }

    var stageToggle = document.getElementById('stage-toggle');
    if (stageToggle) {
      stageToggle.addEventListener('click', function () {
        setStagePaused(!state.stageManuallyPaused, 'manual');
      });
    }

    var marqueeToggle = document.getElementById('marquee-toggle');
    if (marqueeToggle) {
      marqueeToggle.addEventListener('click', function () {
        setMarqueePaused(!state.marqueeManuallyPaused);
      });
    }

    initTablist(
      document.querySelector('#hero-stage [role="tablist"]'),
      document.getElementById('stage-split'),
      function (_tab, idx) {
        setStagePaused(true, 'manual');
        renderStage(idx, false);
      }
    );

    startStageCycle();

    initTablist(
      document.querySelector('.code-tabs[role="tablist"]'),
      document.getElementById('code-display'),
      function (tab) {
        renderCodeTab(tab.getAttribute('data-tab'));
        updateSectionMarks();
        updateRuler();
      }
    );

    var copyCodeBtn = document.getElementById('copy-code-btn');
    if (copyCodeBtn) {
      copyCodeBtn.addEventListener('click', function () {
        var snippet = CODE_SNIPPETS[state.tab];
        copyWithFeedback(copyCodeBtn, snippet ? snippet.code : '');
      });
    }

    var copyInstallBtn = document.getElementById('copy-install-btn');
    if (copyInstallBtn) {
      copyInstallBtn.addEventListener('click', function () {
        var cmd = document.getElementById('install-cmd');
        copyWithFeedback(copyInstallBtn, cmd ? cmd.textContent : 'pip install skyborn');
      });
    }

    var copyAltBtn = document.getElementById('copy-alt-btn');
    if (copyAltBtn) {
      copyAltBtn.addEventListener('click', function () {
        var cmd = document.getElementById('install-alt-cmd');
        copyWithFeedback(copyAltBtn, cmd ? cmd.textContent : '');
      });
    }

    var nbCodes = document.querySelectorAll('.nb-code');
    for (var nc = 0; nc < nbCodes.length; nc++) {
      nbCodes[nc].innerHTML = highlightPython(nbCodes[nc].textContent || '');
    }

    var nbCopyBtns = document.querySelectorAll('.nb-copy-btn');
    for (var nb = 0; nb < nbCopyBtns.length; nb++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          var cell = btn.closest('.nb-cell');
          var codeEl = cell ? cell.querySelector('.nb-code') : null;
          copyWithFeedback(btn, codeEl ? codeEl.textContent : '');
        });
      })(nbCopyBtns[nb]);
    }

    bindApiFilter();
    initScrollableRegions();
    bindRulerEvents();
    updateSectionMarks();
    updateRuler();

    var rafPending = false;
    function scheduleUpdate() {
      if (rafPending) {
        return;
      }
      rafPending = true;
      window.requestAnimationFrame(function () {
        rafPending = false;
        updateRuler();
      });
    }

    window.addEventListener('scroll', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.setAttribute('data-ruler-scrolling', 'on');
        window.clearTimeout(rulerState.scrollIdleTimer);
        rulerState.scrollIdleTimer = window.setTimeout(function () {
          document.documentElement.removeAttribute('data-ruler-scrolling');
        }, 650);
      }
      scheduleUpdate();
    }, { passive: true });

    window.addEventListener('resize', function () {
      syncScrollableRegions(document);
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });

    window.addEventListener('load', function () {
      syncScrollableRegions(document);
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
