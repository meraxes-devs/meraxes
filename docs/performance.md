# Performance

Every run records the wall-clock time of each phase at every snapshot in `<FileNameGalaxies>_timings.txt` (see [Timings](outputs.md#timings)). This page uses those files to show where the time goes in three runs with the full 21-cm calculation, and how each phase scales with the number of MPI ranks. Use it to plan runs and to see which parts of the code limit them.

## Simulations

| Run | Box | Particles | Particle mass | Snapshots | Merger trees | IGM grid |
| --- | --- | --- | --- | --- | --- | --- |
| L210 | 210 *h*⁻¹ cMpc | 4320³ | 9.95 × 10⁶ *h*⁻¹ M☉ | 120, *z* = 30 to 5 | Genesis L210_N4320 trees from VELOCIraptor and TreeFrog: 6.2 × 10⁸ halo entries, 52 GB read | 512³ |
| L210_AUG | 210 *h*⁻¹ cMpc | 4320³, effectively 10374³ | 9.95 × 10⁶ *h*⁻¹ M☉, effectively 7.2 × 10⁵ *h*⁻¹ M☉ | 120, *z* = 30 to 5 | The L210 trees augmented to the atomic-cooling limit with darkforest ([Qiu et al. 2021](https://doi.org/10.1093/mnras/staa3261); {ref}`Balu et al. 2023 <ref-balu2023>`): 3.9 × 10⁹ halo entries, 308 GB read | 512³ |
| L10 | 10 *h*⁻¹ cMpc | 2048³ | 9.94 × 10³ *h*⁻¹ M☉ | 76, *z* = 30 to 10 | L10_N2048 from the test-data record ([doi:10.5281/zenodo.23281409](https://doi.org/10.5281/zenodo.23281409)), from VELOCIraptor and TreeFrog: 9.5 × 10⁷ halo entries, 8 GB read | 128³ |

The augmentation adds the haloes the N-body simulation cannot resolve, down to the atomic-cooling limit: the smallest haloes in L210_AUG have 6 × 10⁷ M☉ at *z* ≈ 12.5, against 3 × 10⁸ M☉ (20 particles) in L210. This gives L210_AUG the halo mass resolution of a simulation of the same volume with 10374³ particles of 7.2 × 10⁵ *h*⁻¹ M☉.

All three runs use the same model parameters: the defaults, the calibrated `Genesis_L210_N4320.par` simulation file (with each box's own simulation lines) and the full 21-cm calculation, i.e. the spin temperature (`Flag_IncludeSpinTemp 1`), the brightness temperature with peculiar velocities (`Flag_Compute21cmBrightTemp 1`, `Flag_IncludePecVelsFor21cm 2`), power spectra (`Flag_ComputePS 1`) and the light-cone (`Flag_ConstructLightcone 1`). L210 and L210_AUG write galaxies and grids at 36 snapshots (48, 58, 75, 82, 86 and 89 to 119); L10 writes them at 48, 58 and 75.

**Hardware.** Each run had one hugemem node of Gadi at NCI Australia to itself: two Intel Xeon Platinum 8268 processors (Cascade Lake, 24 cores each at 2.9 GHz) and 1.5 TB of memory. MPI ranks were bound to cores (`mpirun --bind-to core`). The merger trees and grids were read from, and the output written to, the shared Lustre file system.

**Build.** Meraxes at commit [`7b2fa6b2`](https://github.com/meraxes-devs/meraxes/commit/7b2fa6b262cc103c31b55625f527617ee01126de), the one that added the timings file, with no local changes (as recorded in each output's `gitdiff`). Release (`-march=native -ffast-math`) with GCC 11.1, Open MPI 4.0.7, HDF5 1.10.5, FFTW 3.3.8 and GSL 2.6, without `USE_MINI_HALOS` and `CALC_MAGS`.

## Where the time goes

The timings file splits each snapshot into the phases `input`, `galaxies`, `igm`, `output`, `wait` and `other`. The figures split two of them further with the timers that rank 0 prints in the log: input into the merger trees (`read_halos`, including `select_forests()`) and the density and velocity grids (`read_grid`), and the IGM into building the source grids from the galaxies, the spin temperature (`ComputeTs`) and the ionization (`find_HII_bubbles`). *Other* holds the rest of the IGM (feedback onto the galaxies, 21-cm brightness temperature, power spectra and light-cone), the time ranks spend waiting for each other at phase boundaries, and everything else.

![Wall-clock time of each phase per snapshot and cumulative, for L210_AUG, L210 and L10 on 48 ranks](_static/performance-phases.png)

Time per snapshot (top) and cumulative (bottom) on 48 ranks, the maximum over ranks. Output is drawn only at the output snapshots. Each title gives the run's wall-clock time and the peak memory of its job.

| Phase | L210_AUG | L210 | L10 |
| --- | ---: | ---: | ---: |
| Input: trees | 2,167 s (12%) | 485 s (3%) | 28 s (18%) |
| Input: grids | 261 s (1%) | 456 s (3%) | 0.9 s (0.6%) |
| Galaxies | 387 s (2%) | 48 s (0.3%) | 4.2 s (2.8%) |
| IGM: source grids | 1,003 s (6%) | 811 s (5%) | 8.4 s (5.6%) |
| IGM: spin temperature | 4,330 s (24%) | 4,278 s (28%) | 51 s (34%) |
| IGM: ionization | 7,590 s (42%) | 7,600 s (50%) | 27 s (18%) |
| Output | 1,968 s (11%) | 1,303 s (8%) | 9.5 s (6.3%) |
| Other | 574 s (3%) | 398 s (3%) | 21 s (14%) |
| **Total** | **18,193 s (5.05 h)** | **15,345 s (4.26 h)** | **150 s** |
| Memory | 771 GB | 503 GB | 47 GB |

- **The IGM calculation dominates.** On the 512³ grid the ionization takes about 60 s and the spin temperature 25 to 40 s per snapshot, at every redshift. Their cost is set by the grid, not by the galaxies, so they are the same in L210 and L210_AUG, and together they take two-thirds (L210_AUG) to three-quarters (L210) of the run.
- **The galaxy physics is cheap:** 0.3% of L210 and 2% of L210_AUG, growing with the number of galaxies.
- **Reading the merger trees grows with the number of haloes.** In L210 it goes from 0.02 s per snapshot at *z* ≈ 20 to 15 s at *z* = 5. L210_AUG has six times as many haloes; there it reaches 40 s per snapshot and 12% of the run. The spike at the first snapshot with haloes is `select_forests()` (53 to 84 s), which assigns the forests to ranks once.
- **Output** takes 36 to 55 s at each output snapshot, mostly for the 512³ grids (about 11 GB per output snapshot, against under 3 GB of galaxies), so its share grows with the number of output snapshots.

**Runs without the IGM calculation.** The 21-cm calculation can be switched off when it is not needed: `Flag_IncludeSpinTemp 0` skips the spin temperature, and `Flag_PatchyReion 0` skips the grid calculation altogether, with the reionization feedback on galaxies then taken from a global prescription (`Flag_ReionizationModifier`, see [Model parameters](inputs.md#model-parameters)). Reading the merger trees then dominates: in L210_AUG it already takes 5.6 times as long as the galaxy physics.

## Strong scaling

L10 was run on 1, 2, 4, 8, 16, 32 and 48 ranks, three times each, on the same type of node. The points are the median of the three runs and the bars their full range. The setup before the first snapshot is left out (see [Caveats](#caveats)).

![Strong scaling of each phase on L10 from 1 to 48 ranks, and the parallel efficiency](_static/performance-scaling.png)

Median time of each phase in seconds:

| Ranks | Input: trees | Input: grids | Galaxies | IGM: source grids | IGM: spin temperature | IGM: ionization | Output | Other | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11 | 17 | 127 | 90 | 951 | 598 | 68 | 60 | 1921 |
| 2 | 44 | 10 | 71 | 49 | 513 | 351 | 53 | 66 | 1139 |
| 4 | 39 | 5.7 | 38 | 32 | 268 | 168 | 23 | 22 | 595 |
| 8 | 28 | 2.4 | 22 | 21 | 157 | 91 | 16 | 14 | 349 |
| 16 | 30 | 1.4 | 13 | 15 | 94 | 49 | 11 | 13 | 221 |
| 32 | 28 | 0.8 | 6.3 | 11 | 59 | 28 | 8.4 | 7.6 | 148 |
| 48 | 28 | 0.9 | 4.2 | 8.4 | 51 | 27 | 9.5 | 8.6 | 135 |

| Phase | Speed-up from 1 to 48 ranks | Parallel efficiency at 48 ranks |
| --- | ---: | ---: |
| Input: trees | 0.4× | 0.01 |
| Input: grids | 18.6× | 0.39 |
| Galaxies | 30.1× | 0.63 |
| IGM: source grids | 10.7× | 0.22 |
| IGM: spin temperature | 18.6× | 0.39 |
| IGM: ionization | 22.2× | 0.46 |
| Output | 7.2× | 0.15 |
| Other | 7.0× | 0.15 |
| **Total** | **14.2×** | **0.30** |

- **Overall**, a run takes 32 min on one rank and 2.3 min on 48.
- **The galaxy physics scales best.** Each forest lives on one rank, so it needs no communication.
- **The spin temperature and ionization** speed up about 20 times. From 32 to 48 ranks they gain only 1.15 and 1.05 times: the 128 slabs of the grid give some ranks 3 slabs at 48 ranks against 4 at 32, so the gain can be at most 1.33 times.
- **Reading the merger trees does not speed up.** It takes 11 s on one rank and about 28 s on 8 or more, because every rank receives the whole of each snapshot: for each tenth of a snapshot's haloes, ranks 1 to 16 in turn read one of the 16 halo properties and broadcast it to all ranks, and each rank then goes through every halo and keeps those in its own forests. Only one read is in progress at a time, and the time each rank spends receiving and checking the data does not shrink with more ranks. With more than one rank, `select_forests()` adds a fixed 7 to 8 s at the start. The reading could be made faster by reading the 16 properties at once on different ranks before broadcasting them, or by sending each rank only the haloes in its forests instead of broadcasting everything.

## Caveats

- **Step timers.** The tree, grid, source-grid, spin-temperature and ionization times come from rank 0's log timers, while the phases in the timings file are the maximum over ranks. The difference is counted in *other*.
- **Setup.** In these runs `RecombinationDir` had no cached `recombination_tables.h5`, so every run rebuilt the recombination tables before the first snapshot: 476 s on one rank and 14 s on 48. Runs normally load the cached tables, so the scaling leaves the setup out.
- **Shared file system.** The L10 tree file sits on a single Lustre stripe, and a node keeps it in its page cache after a job has read it. The first job on each node read it from disk (37 to 104 s of input instead of about 30 s), more slowly while other jobs read the same file. These reads give the wide bars on input in the scaling figure; output, written to the same file system, varies by up to a third between repeats. The medians come from runs that found the file cached, except at 2 and 4 ranks, where all three repeats read it from disk. L210 and L210_AUG read their trees from disk.
- **L10 velocities.** The L10 grids have no velocity fields, so the `Vz` read fails in these runs (which use `Flag_IncludePecVelsFor21cm 2` for all boxes) and the L10 21-cm maps are not physical. The timings are not affected.
