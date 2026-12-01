# Testing

Meraxes has two kinds of tests:

- **Unit tests** check individual physics modules (cooling, black-hole feedback, emission lines, parameter parsing).
- **Regression tests** run the whole model on a small simulation and compare the results with stored references, so any change to the outputs is caught.

GitHub Actions runs both on every push and pull request (see [Continuous integration](#continuous-integration)).

## Running the tests

Configure a Debug build with the tests enabled. `MERAXES_TESTDATA_DIR` is only needed for the regression tests:

```sh
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTS=ON -DMERAXES_TESTDATA_DIR=/path/to/testdata
make
ctest -LE regression    # unit tests
ctest -L regression     # regression tests
```

Debug builds compile with `-Werror=implicit` and run under AddressSanitizer and UBSan. The tests need:

| Tests | Requirement |
|---|---|
| Unit tests | [Criterion](https://github.com/Snaipe/Criterion) |
| Regression runs | MPI; each run uses 2 ranks |
| Regression comparisons | Python 3 with `h5py` and `numpy` |
| Regression plots (optional) | `matplotlib` |

Without Criterion, only the two standalone drivers are built. Without Python, the regression runs still happen but aren't compared.

| Unit test | Checks |
|---|---|
| `test_parse_snaplist` | Parsing of snapshot lists such as `OutputSnapshots`. |
| `test_cooling` | Cooling tables, cooling rates and the streaming-velocity cooling mass. |
| `test_blackhole_feedback` | Black-hole emissivity, accretion time and luminosities. |
| `test_emission_lines` | [O III] coefficients, the metallicity-dependent temperature and recombination coefficient, the luminosity normalization, per-event luminosities and the LOIII-weighted ionization parameter. |
| `test_xray_luminosity` | Deterministic metallicity-dependent luminosities, normalization, source units, metallicity-weighted sources and empirical scatter with metallicity disabled. |
| `test_star_forming_metallicity` | Per-event X-ray weights and [O III] luminosities from the star-forming gas metallicity through star formation, feedback, mergers and snapshot reset. |
| `test_agn_xray_heating` | GAL, Pop. III and AGN spectral normalization, and disabled-band boundaries. |
| `test_xray_params` | Rejecting mixed metallicity/scatter parameters and accepting separate modes. |
| `test_timing` | Charging wall-clock time to nested phases, and the per-snapshot timings file. |
| `main_cooling`, `main_blackhole_feedback` | Standalone drivers that print the same quantities for given inputs. |

`test_agn_xray_heating` checks that disabling AGN, or selecting soft AGN only,
allows `NuXrayMax = NuXraySoftCut` without evaluating an unused hard-band
normalization. Enabled bands must have finite parameters and positive width;
the existing heating error checks reject invalid enabled-band prefactors.
The tests also compare active-band normalization with an independent numerical
integration for spectral indices 1.0, 1.7 and 2.2.

## Metallicity-dependent X-ray luminosity tests

`test_xray_luminosity` covers deterministic metallicity-dependent luminosities,
source units, the low-metallicity plateau, instantaneous and cumulative
metallicity-weighted sources, and the unchanged empirical scatter path with
metallicity disabled.
`test_xray_params` checks that the mixed model is rejected and the separate
models are accepted. The rejection test replaces MPI termination with process
exit while retaining the production parameter validation.

`test_agn_xray_heating` checks spectral normalization for GAL, Pop. III and both
AGN bands, including disabled and zero-width bands. `test_star_forming_metallicity`
checks the per-event X-ray weights and [O III] luminosities, including
a merger-induced burst and subsequent feedback with synthetic energy tables, and
that the weights equal `Sfr` and `GrossStellarMass` exactly when the
metallicity dependence is disabled.

Build and run these tests in all four combinations of `USE_STOCHASTICITY` and
`USE_MINI_HALOS`:

```bash
for stoch in OFF ON; do
  for mini in OFF ON; do
    build_dir="build_xray_test_${stoch}_${mini}"
    cmake -S . -B "$build_dir" \
      -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTS=ON \
      -DUSE_STOCHASTICITY="$stoch" -DUSE_MINI_HALOS="$mini" \
      -DHDF5_PREFER_PARALLEL=ON
    cmake --build "$build_dir" --parallel 4 \
      --target test_xray_luminosity test_star_forming_metallicity \
               test_agn_xray_heating test_xray_params
    ASAN_OPTIONS=detect_leaks=0 ctest --test-dir "$build_dir" \
      --output-on-failure --no-tests=error \
      -R '^test_(xray_luminosity|star_forming_metallicity|agn_xray_heating|xray_params)$'
  done
done
```

Criterion is required. If it is installed under a custom prefix, pass
`-DCRITERION_INCLUDE_DIR=/path/to/criterion/include` and
`-DCRITERION_LIBRARY=/path/to/criterion/lib/libcriterion.so` to CMake.

The end-to-end setups are `xray` and
`xray_metallicity` in the default build, and `stochasticity` and `xray_metallicity`
in the stochasticity build. The metallicity setup has `XrayScatterDex=0` and
`Flag_SourceRecalibration=0` in both builds. The former combined
`xray_metallicity_scatter` setup is retired. Its earlier results are historical
validation records, not references for a supported model.

For end-to-end checks, add
`-DMERAXES_TESTDATA_DIR=/path/to/testdata -DREGRESSION_COMPARE=strict` when
configuring the two builds with `USE_MINI_HALOS=OFF`, then build `meraxes`
and run:

```bash
cmake --build build_xray_test_OFF_OFF --target meraxes --parallel 4
cmake --build build_xray_test_ON_OFF --target meraxes --parallel 4
ASAN_OPTIONS=detect_leaks=0 ctest --test-dir build_xray_test_OFF_OFF \
  --output-on-failure --no-tests=error \
  -R '^regression_xray(_metallicity)?(_|$)'
ASAN_OPTIONS=detect_leaks=0 ctest --test-dir build_xray_test_ON_OFF \
  --output-on-failure --no-tests=error \
  -R '^regression_(stochasticity|xray_metallicity)(_|$)'
```

The flag-off `xray` and `stochasticity` references and the deterministic
`xray_metallicity` reference remain unchanged. Run strict comparisons before
accepting changes to those references. See the
[reference README](https://github.com/meraxes-devs/meraxes/blob/master/src/tests/regression/reference/README.md) for provenance.

## Regression tests

### Test data

The regression tests use **Genesis L10_N512**, published on Zenodo ([doi:10.5281/zenodo.23281409](https://doi.org/10.5281/zenodo.23281409)): a dark-matter-only box of 10 *h*⁻¹ cMpc with 512³ particles and 76 snapshots from *z* ≈ 30 to 10. Download `L10_N512.zip` and unzip it:

```sh
unzip L10_N512.zip -d /path/to/testdata
```

This creates `/path/to/testdata/L10_N512/` with `a_list.txt`, the 32³ density grids in `grids/` and the trees in `trees/`. Point `MERAXES_TESTDATA_DIR` at `/path/to/testdata`. The simulation parameters are in `input/params/simulations/Genesis_L10_N512.par`.

### Setups

Each setup is an `input.par` template in `src/tests/regression/setups/`. All of them use:

| Setting | Value |
|---|---|
| Simulation | `Genesis_L10_N512.par` (`ReionGridDim` 32) |
| MPI ranks | 2 |
| `RandomSeed` | 1809 |
| `OutputSnapshots` | 48, 63, 75 (*z* = 15, 12, 10) |
| Everything else | `input/params/defaults.par` |

Keep the seed, MPI rank count, build settings and library versions fixed when
checking repeat-run reproducibility. The setups below run in their listed
build configurations; the deterministic `xray_metallicity` setup also runs in
the stochasticity build as described below.

| Setup | Build | Changes from the defaults | Covers |
|---|---|---|---|
| `default` | default | none | Galaxy formation, black-hole feedback, patchy reionization, HMF, SMF, QuasarLF, OIIILF |
| `igm` | default | `Flag_IncludeRecombinations 1`, `ReionUVBFlag 2`, `Flag_FescCGMSuppression 2` | Temperature-dependent recombinations, residual neutral fraction, clumping, CGM suppression of the escape fraction |
| `xray` | default | `Flag_IncludeSpinTemp 1`, `Flag_Compute21cmBrightTemp 1`, `Flag_ComputePS 1`, `Flag_IncludeAGNXray 1`, `Flag_OutputXrayLF 1`, `Flag_BHARExponentialCut 1` | Spin temperature, 21-cm brightness temperature and power spectrum, HMXB and AGN X-ray heating, obscuration, XrayLF |
| `mini_halos` | `-DUSE_MINI_HALOS=ON` | as `xray`, plus `Flag_IncludeLymanWerner 1`, `Flag_IncludeMetalEvo 1`, `MetalGridDim 32` | Pop. III stars, Lyman–Werner feedback (including AGN), IGM metal enrichment |
| `calc_mags` | `-DCALC_MAGS=ON -DMAGS_N_SNAPS=3 -DMAGS_N_BANDS=2` | `TargetSnaps 48, 63, 75`, `RestBands 1550, 1650, 4958, 5058` | Photometry, UVLF, DustyLF, OIIIDustyLF |
| `stochasticity` | `-DUSE_STOCHASTICITY=ON` | spin temperature and power spectrum, `EscapeFracScatterDex 0.3`, `XrayScatterDex 0.3`, `Flag_SourceRecalibration 1` | Escape-fraction and X-ray scatter, source recalibration |

The `xray_metallicity` setup adds `Flag_UseXrayMetallicity=1` to `xray`,
with `XrayScatterDex=0` and `Flag_SourceRecalibration=0`. It runs in both default
and stochasticity builds against the same deterministic reference. The
`stochasticity` setup retains the empirical scatter model with metallicity disabled.

In Debug builds the runs take from about 10 s (`default`, `igm`, `calc_mags`) to 2–3 minutes (`xray`, `mini_halos`).

### What is compared

After each run, `src/tests/regression/compare.py` summarises the output in a small HDF5 file and compares it with `src/tests/regression/reference/<setup>.h5`. For each output snapshot, the summary holds:

- every distribution function the run writes (bin centre, φ and its uncertainty);
- galaxy counts by type, and box totals of the main mass, metal and emission fields;
- the 5, 16, 50, 84 and 95% quantiles of log₁₀ of key galaxy properties (`Mvir`, `StellarMass`, `ColdGas`, `Sfr`, `BlackHoleMass`, `LOIII`, `ionization_param`, `Fesc`, `tau_cgm`);
- volume- and mass-weighted means of the reionization and 21-cm grids, the median log₁₀ `t_resp` and the 21-cm power spectrum;

plus the X-ray emissivity histories. The CMake option `REGRESSION_COMPARE` chooses how strictly they're compared:

| Mode | Tolerances | Used by |
|---|---|---|
| `strict` | Counts exact; everything else to 10⁻⁶ relative. | CI, whose references come from the same build environment. |
| `loose` (default) | Distribution functions within 3σ of their uncertainties; counts within 3√N or 1%; log₁₀ medians and 16/50/84% quantiles within 0.05 dex; other quantities within 1%. | Other machines, where compiler and library differences shift results slightly. |

In both modes a quantity that appears or disappears also fails the test. The references pass loose comparisons with runs built on Gadi with GCC 11.

### Plots

Configure with `-DREGRESSION_PLOTS=ON` to have each comparison plot the run over its reference in `plots/` next to its `summary.h5`, or plot any summary by hand:

```sh
python3 src/tests/regression/compare.py plot src/tests/regression/reference/<setup>.h5 plots/ --new <summary.h5>
```

Each setup gets three figures. The reference is drawn as lines (with ±σ or quantile bands) and the run as points; panels holding a quantity that differs beyond tolerance get a red title. The reference figures themselves are in `src/tests/regression/reference/plots/` and are shown in
[Reference figures](#reference-figures).

### Reference figures

The current references, plotted from the runs recorded in their provenance. Each figure shows a reference
on its own; plotting a comparison adds the new run as points. The figures are updated together with
the references.

#### `default`

Galaxy formation, black-hole feedback and patchy reionization with the default parameters.

```{figure} ../src/tests/regression/reference/plots/default_distributions.png
:alt: default reference: distribution functions
:width: 100%

`default`: Distribution functions at *z* = 15, 12 and 10.
```

```{figure} ../src/tests/regression/reference/plots/default_galaxies.png
:alt: default reference: galaxy properties
:width: 100%

`default`: Quantiles of galaxy properties, galaxy counts and box totals against redshift.
```

```{figure} ../src/tests/regression/reference/plots/default_igm.png
:alt: default reference: IGM quantities
:width: 100%

`default`: Averages of the reionization grids against redshift.
```

#### `igm`

Temperature-dependent recombinations, residual neutral fraction, clumping and CGM suppression of the escape fraction.

```{figure} ../src/tests/regression/reference/plots/igm_distributions.png
:alt: igm reference: distribution functions
:width: 100%

`igm`: Distribution functions at *z* = 15, 12 and 10.
```

```{figure} ../src/tests/regression/reference/plots/igm_galaxies.png
:alt: igm reference: galaxy properties
:width: 100%

`igm`: Quantiles of galaxy properties, galaxy counts and box totals against redshift.
```

```{figure} ../src/tests/regression/reference/plots/igm_igm.png
:alt: igm reference: IGM quantities
:width: 100%

`igm`: Averages of the reionization grids against redshift.
```

#### `xray`

Spin temperature, 21-cm brightness temperature and power spectrum, with HMXB and AGN X-ray heating.

```{figure} ../src/tests/regression/reference/plots/xray_distributions.png
:alt: xray reference: distribution functions
:width: 100%

`xray`: Distribution functions at *z* = 15, 12 and 10.
```

```{figure} ../src/tests/regression/reference/plots/xray_galaxies.png
:alt: xray reference: galaxy properties
:width: 100%

`xray`: Quantiles of galaxy properties, galaxy counts and box totals against redshift.
```

```{figure} ../src/tests/regression/reference/plots/xray_igm.png
:alt: xray reference: IGM quantities
:width: 100%

`xray`: Averages of the reionization and 21-cm grids against redshift, the 21-cm power spectrum and the X-ray emissivity histories.
```

#### `mini_halos`

Pop. III stars, Lyman–Werner feedback and IGM metal enrichment, on top of `xray`.

```{figure} ../src/tests/regression/reference/plots/mini_halos_distributions.png
:alt: mini_halos reference: distribution functions
:width: 100%

`mini_halos`: Distribution functions at *z* = 15, 12 and 10.
```

```{figure} ../src/tests/regression/reference/plots/mini_halos_galaxies.png
:alt: mini_halos reference: galaxy properties
:width: 100%

`mini_halos`: Quantiles of galaxy properties, galaxy counts and box totals against redshift.
```

```{figure} ../src/tests/regression/reference/plots/mini_halos_igm.png
:alt: mini_halos reference: IGM quantities
:width: 100%

`mini_halos`: Averages of the reionization and 21-cm grids against redshift, the 21-cm power spectrum and the X-ray emissivity histories.
```

#### `calc_mags`

Photometry and the UV and dust-attenuated luminosity functions.

```{figure} ../src/tests/regression/reference/plots/calc_mags_distributions.png
:alt: calc_mags reference: distribution functions
:width: 100%

`calc_mags`: Distribution functions at *z* = 15, 12 and 10.
```

```{figure} ../src/tests/regression/reference/plots/calc_mags_galaxies.png
:alt: calc_mags reference: galaxy properties
:width: 100%

`calc_mags`: Quantiles of galaxy properties, galaxy counts and box totals against redshift.
```

```{figure} ../src/tests/regression/reference/plots/calc_mags_igm.png
:alt: calc_mags reference: IGM quantities
:width: 100%

`calc_mags`: Averages of the reionization grids against redshift.
```

#### `stochasticity`

Escape-fraction and X-ray scatter with source recalibration, with spin temperature on.

```{figure} ../src/tests/regression/reference/plots/stochasticity_distributions.png
:alt: stochasticity reference: distribution functions
:width: 100%

`stochasticity`: Distribution functions at *z* = 15, 12 and 10.
```

```{figure} ../src/tests/regression/reference/plots/stochasticity_galaxies.png
:alt: stochasticity reference: galaxy properties
:width: 100%

`stochasticity`: Quantiles of galaxy properties, galaxy counts and box totals against redshift.
```

```{figure} ../src/tests/regression/reference/plots/stochasticity_igm.png
:alt: stochasticity reference: IGM quantities
:width: 100%

`stochasticity`: Averages of the reionization and 21-cm grids against redshift, the 21-cm power spectrum and the X-ray emissivity histories.
```

### Updating the references

When a change alters the results on purpose, the regression comparisons fail. Each CI regression job uploads an artifact, `regression-summaries-<config>`, holding every setup's `summary.h5` and its plots over the reference. To accept the new results:

1. Download the artifacts of the failing run.
2. Copy each `<setup>/summary.h5` to `src/tests/regression/reference/<setup>.h5`, and each `<setup>/plots/*.png` to `src/tests/regression/reference/plots/`.
3. Commit them in the same pull request, and paste the output of `python3 compare.py diff <old reference> <new summary>` into its description so reviewers can see what moved.

Prefer references generated by CI, whose comparisons use strict mode. For local regeneration, use the same build settings and MPI rank count, require the unchanged control setups to pass strict comparisons, and record the exact source state and toolchain in the reference README. The next CI run still checks the updated references in strict mode.

## Continuous integration

`.github/workflows/tests.yml` runs on every push and pull request, and can be started by hand from the Actions tab. Each job builds Meraxes in Debug, runs the unit tests and drivers, and, where a setup exists, the regression tests on the L10_N512 data, downloaded from Zenodo and cached. To save time, only the configurations a change can affect are built:

| Configuration | Regression setups | Runs when |
|---|---|---|
| default | `default`, `igm`, `xray`, `xray_metallicity` | always |
| mini-halos | `mini_halos` | a changed C source or header mentions `USE_MINI_HALOS` |
| calc-mags | `calc_mags` | a changed C source or header mentions `CALC_MAGS`, `USE_JWST` or `USE_HST` |
| stochasticity | `stochasticity`, `xray_metallicity` | a changed C source or header mentions `USE_STOCHASTICITY` |
| stochasticity-mini-halos | none (unit tests only) | as stochasticity |

Every configuration runs when the build system, the workflow, `src/tests/regression/` or `input/` changes, on manual runs, and when the changes can't be determined.

A final job, `All tests passed`, succeeds only if every configuration did. Branch protection requires this one check, since the names of the configuration jobs change from run to run.

## Formatting

C, C++ and CUDA sources under `src/` follow the repository's `.clang-format`, checked with clang-format 14 by `.github/workflows/clang-format-check.yml`. The check fails with the diff to apply; it doesn't fix the code for you. Format your changes before pushing:

```bash
pipx install clang-format==14.0.6  # once; other versions format differently
tools/format.sh                    # format every source under src/
tools/format.sh src/core/foo.c     # or just the files you changed
tools/format.sh --check            # change nothing, show what would change
```

To check every commit automatically, enable the pre-commit hook once per clone:

```bash
git config core.hooksPath .githooks
```

It refuses a commit whose staged sources aren't formatted. Run `tools/format.sh` on the files it lists, stage them again, and commit. If clang-format 14 isn't installed, the hook skips the check and lets the commit through.
