#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "meraxes.h"
#include "timing.h"

// Wall-clock time per snapshot and phase. Each rank charges the time between two stack
// changes to the phase on top of the stack. At the end of a snapshot the ranks' times are
// reduced to their maximum and mean, which rank 0 writes to <OutputDir>/<FileNameGalaxies>_timings.txt
// and sums for a summary at the end of the run. Barriers at the phase boundaries
// (timing_sync) charge the time a rank spends waiting for the slowest one to TIMING_WAIT, so
// each phase holds the rank's own work. When Meraxes runs as a library for parameter
// inference (FlagMCMC) nothing is synchronised, reduced or written.

#define TIMING_MAX_DEPTH 8

// Order of the phases in the file and the summary.
static const timing_phase_t report_order[TIMING_N_PHASES] = { TIMING_INPUT,  TIMING_GALAXIES, TIMING_IGM,
                                                              TIMING_OUTPUT, TIMING_WAIT,     TIMING_OTHER };
static const char* phase_names[TIMING_N_PHASES] = {
  [TIMING_OTHER] = "other", [TIMING_INPUT] = "input",   [TIMING_GALAXIES] = "galaxies",
  [TIMING_IGM] = "igm",     [TIMING_OUTPUT] = "output", [TIMING_WAIT] = "wait",
};

static double (*timing_clock)(void) = MPI_Wtime;
static double run_start = -1.0; // < 0 until timing_start_run(), e.g. when run as a library
static bool setup_done = false;
static bool enabled = false;

static timing_phase_t stack[TIMING_MAX_DEPTH];
static int depth = 0;
static double last_change = 0.0;
static double last_snapshot_end = 0.0;
static double snapshot_seconds[TIMING_N_PHASES];

// Rank 0: per-snapshot maxima and means summed over the snapshots.
static double summed_max[TIMING_N_PHASES + 1];
static double summed_mean[TIMING_N_PHASES + 1];
static double setup_max = 0.0;
static double setup_mean = 0.0;
static FILE* timing_file = NULL;

void timing_set_clock(double (*clock)(void))
{
  timing_clock = clock;
}

const double* timing_snapshot_seconds(void)
{
  return snapshot_seconds;
}

void timing_start_run(void)
{
  run_start = timing_clock();
}

static void charge_top(double now)
{
  if (depth > 0)
    snapshot_seconds[stack[depth - 1]] += now - last_change;
  last_change = now;
}

void timing_push(timing_phase_t phase)
{
  assert(depth < TIMING_MAX_DEPTH);
  charge_top(timing_clock());
  stack[depth++] = phase;
}

void timing_pop(void)
{
  assert(depth > 0);
  charge_top(timing_clock());
  depth--;
}

void timing_sync(void)
{
  if (!enabled)
    return;

  timing_push(TIMING_WAIT);
  MPI_Barrier(run_globals.mpi_comm);
  timing_pop();
}

// Maximum and mean over the ranks of n values, valid on rank 0.
static void reduce_max_mean(const double* values, double* max, double* mean, int n)
{
  MPI_Reduce(values, max, n, MPI_DOUBLE, MPI_MAX, 0, run_globals.mpi_comm);
  MPI_Reduce(values, mean, n, MPI_DOUBLE, MPI_SUM, 0, run_globals.mpi_comm);
  for (int ii = 0; ii < n; ii++)
    mean[ii] /= (double)run_globals.mpi_size;
}

static void open_timing_file(void)
{
  char fname[2 * STRLEN + 16];
  snprintf(
    fname, sizeof(fname), "%s/%s_timings.txt", run_globals.params.OutputDir, run_globals.params.FileNameGalaxies);

  timing_file = fopen(fname, "w");
  if (timing_file == NULL) {
    mlog_error("Could not open %s; the timings will only be logged.", fname);
    return;
  }

  fprintf(timing_file,
          "# Meraxes wall-clock time per snapshot and phase [s]: maximum and mean over %d MPI ranks.\n"
          "# input: merger trees and density/velocity grids; galaxies: galaxy physics and matching\n"
          "# galaxies to haloes; igm: source grids, ionization, heating, 21-cm statistics and feedback\n"
          "# onto galaxies; output: galaxy and grid files; wait: idle at phase boundaries (load\n"
          "# imbalance); other: everything else; total: the rank's whole snapshot.\n"
          "# setup (before the first snapshot): max %.6g, mean %.6g\n"
          "snapshot redshift",
          run_globals.mpi_size,
          setup_max,
          setup_mean);
  for (int ii = 0; ii < TIMING_N_PHASES; ii++)
    fprintf(timing_file, " %s_max %s_mean", phase_names[report_order[ii]], phase_names[report_order[ii]]);
  fprintf(timing_file, " total_max total_mean\n");
  fflush(timing_file);
}

void timing_begin_loop(void)
{
  const double now = timing_clock();

  depth = 0;
  last_snapshot_end = now;
  memset(snapshot_seconds, 0, sizeof(snapshot_seconds));
  memset(summed_max, 0, sizeof(summed_max));
  memset(summed_mean, 0, sizeof(summed_mean));

  enabled = !run_globals.params.FlagMCMC;
  if (!enabled)
    return;

  // Setup (reading parameters, tables and forest statistics) is counted once.
  if (!setup_done) {
    double setup = (run_start >= 0.0) ? now - run_start : 0.0;
    reduce_max_mean(&setup, &setup_max, &setup_mean, 1);
    setup_done = true;
  }

  if (run_globals.mpi_rank == 0)
    open_timing_file();
}

void timing_end_snapshot(int snapshot)
{
  assert(depth == 0);

  if (enabled) {
    double values[TIMING_N_PHASES + 1] = { 0 };
    double max[TIMING_N_PHASES + 1] = { 0 };
    double mean[TIMING_N_PHASES + 1] = { 0 };

    for (int ii = 0; ii < TIMING_N_PHASES; ii++) {
      values[ii] = snapshot_seconds[ii];
      values[TIMING_N_PHASES] += snapshot_seconds[ii];
    }
    reduce_max_mean(values, max, mean, TIMING_N_PHASES + 1);

    if (run_globals.mpi_rank == 0) {
      for (int ii = 0; ii <= TIMING_N_PHASES; ii++) {
        summed_max[ii] += max[ii];
        summed_mean[ii] += mean[ii];
      }

      if (timing_file != NULL) {
        fprintf(timing_file, "%d %.4f", snapshot, run_globals.ZZ[snapshot]);
        for (int ii = 0; ii < TIMING_N_PHASES; ii++)
          fprintf(timing_file, " %.6g %.6g", max[report_order[ii]], mean[report_order[ii]]);
        fprintf(timing_file, " %.6g %.6g\n", max[TIMING_N_PHASES], mean[TIMING_N_PHASES]);
        fflush(timing_file);
      }
    }
  }

  memset(snapshot_seconds, 0, sizeof(snapshot_seconds));
  last_snapshot_end = timing_clock();
}

void timing_end_loop(void)
{
  if (!enabled)
    return;

  // Freeing galaxies, closing files and writing the master file, after the last snapshot.
  double finish = timing_clock() - last_snapshot_end;
  double finish_max = 0.0, finish_mean = 0.0;
  reduce_max_mean(&finish, &finish_max, &finish_mean, 1);

  if (run_globals.mpi_rank == 0) {
    mlog("Wall-clock time by phase [s], per-snapshot maxima and means over %d ranks, summed:",
         MLOG_OPEN,
         run_globals.mpi_size);
    mlog("%-9s %12.4g %12.4g", MLOG_MESG, "setup", setup_max, setup_mean);
    for (int ii = 0; ii < TIMING_N_PHASES; ii++)
      mlog("%-9s %12.4g %12.4g",
           MLOG_MESG,
           phase_names[report_order[ii]],
           summed_max[report_order[ii]],
           summed_mean[report_order[ii]]);
    mlog("%-9s %12.4g %12.4g", MLOG_MESG, "finish", finish_max, finish_mean);
    if (run_start >= 0.0)
      mlog("%-9s %12.4g", MLOG_MESG, "wall", timing_clock() - run_start);
    mlog("", MLOG_CLOSE);

    if (timing_file != NULL) {
      fprintf(timing_file, "# summed over snapshots:");
      for (int ii = 0; ii < TIMING_N_PHASES; ii++)
        fprintf(timing_file,
                " %s %.6g %.6g",
                phase_names[report_order[ii]],
                summed_max[report_order[ii]],
                summed_mean[report_order[ii]]);
      fprintf(timing_file, " total %.6g %.6g\n", summed_max[TIMING_N_PHASES], summed_mean[TIMING_N_PHASES]);
      fprintf(timing_file,
              "# finish (closing files and writing the master file): max %.6g, mean %.6g\n",
              finish_max,
              finish_mean);
      fclose(timing_file);
      timing_file = NULL;
    }
  }
}
