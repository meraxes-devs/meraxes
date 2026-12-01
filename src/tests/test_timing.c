#define _MAIN
#include <criterion/criterion.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/timing.h"
#include "meraxes.h"

// A clock the tests move by hand.
static double fake_now = 0.0;

static double fake_clock(void)
{
  return fake_now;
}

static void setup(void)
{
  int argc = 0;
  char** argv = NULL;
  MPI_Init(&argc, &argv);
  init_mlog(MPI_COMM_WORLD, stdout, stdout, stderr);

  memset(&run_globals, 0, sizeof(run_globals));
  run_globals.mpi_comm = MPI_COMM_WORLD;
  run_globals.mpi_rank = 0;
  run_globals.mpi_size = 1;
  static double redshifts[] = { 20.0, 15.0 };
  run_globals.ZZ = redshifts;

  fake_now = 0.0;
  timing_set_clock(fake_clock);
}

static void teardown(void)
{
  MPI_Finalize();
}

TestSuite(timing, .init = setup, .fini = teardown);

// Time goes to the phase on top of the stack, so a nested phase pauses the enclosing one.
Test(timing, nested_phases_charge_the_innermost)
{
  run_globals.params.FlagMCMC = 1; // as in parameter inference: no barriers, reductions or file
  timing_begin_loop();

  timing_push(TIMING_OTHER);
  fake_now = 1.0;
  timing_push(TIMING_INPUT);
  fake_now = 3.0;
  timing_pop();
  fake_now = 4.0;
  timing_push(TIMING_IGM);
  fake_now = 5.0;
  timing_push(TIMING_INPUT);
  fake_now = 7.0;
  timing_pop();
  fake_now = 7.5;
  timing_push(TIMING_OUTPUT);
  fake_now = 8.0;
  timing_pop();
  fake_now = 9.0;
  timing_pop();
  fake_now = 10.0;
  timing_sync();
  timing_pop();

  const double* seconds = timing_snapshot_seconds();
  cr_expect_float_eq(seconds[TIMING_OTHER], 3.0, 1e-12);  // 0-1, 3-4, 9-10
  cr_expect_float_eq(seconds[TIMING_INPUT], 4.0, 1e-12);  // 1-3, 5-7
  cr_expect_float_eq(seconds[TIMING_IGM], 2.5, 1e-12);    // 4-5, 7-7.5, 8-9
  cr_expect_float_eq(seconds[TIMING_OUTPUT], 0.5, 1e-12); // 7.5-8
  cr_expect_eq(seconds[TIMING_WAIT], 0.0);
  cr_expect_eq(seconds[TIMING_GALAXIES], 0.0);

  timing_end_snapshot(0);
  for (int ii = 0; ii < TIMING_N_PHASES; ii++)
    cr_expect_eq(timing_snapshot_seconds()[ii], 0.0);
}

static char* read_file(const char* fname)
{
  FILE* fp = fopen(fname, "r");
  cr_assert_not_null(fp);
  static char buffer[4096];
  size_t n = fread(buffer, 1, sizeof(buffer) - 1, fp);
  buffer[n] = '\0';
  fclose(fp);
  return buffer;
}

// One row per snapshot with the maximum and mean over ranks (equal for one rank), the setup
// time in the header, and the sums and the finishing time at the end.
Test(timing, file_has_a_row_per_snapshot_and_a_summary)
{
  char dir[] = "timing_test_XXXXXX";
  cr_assert_not_null(mkdtemp(dir));
  strcpy(run_globals.params.OutputDir, dir);
  strcpy(run_globals.params.FileNameGalaxies, "meraxes");
  run_globals.params.FlagMCMC = 0;

  timing_start_run();
  fake_now = 2.0;
  timing_begin_loop();
  for (int snapshot = 0; snapshot < 2; snapshot++) {
    timing_push(TIMING_OTHER);
    fake_now += 1.0;
    timing_push(TIMING_GALAXIES);
    fake_now += 3.0;
    timing_pop();
    timing_sync();
    timing_pop();
    timing_end_snapshot(snapshot);
  }
  fake_now += 0.5;
  timing_end_loop();

  char fname[64];
  snprintf(fname, sizeof(fname), "%s/meraxes_timings.txt", dir);
  const char* text = read_file(fname);

  cr_expect_not_null(strstr(text, "over 1 MPI ranks"));
  cr_expect_not_null(strstr(text, "# setup (before the first snapshot): max 2, mean 2\n"));
  cr_expect_not_null(strstr(text,
                            "snapshot redshift input_max input_mean galaxies_max galaxies_mean igm_max igm_mean "
                            "output_max output_mean wait_max wait_mean other_max other_mean total_max total_mean\n"));
  cr_expect_not_null(strstr(text, "\n0 20.0000 0 0 3 3 0 0 0 0 0 0 1 1 4 4\n"));
  cr_expect_not_null(strstr(text, "\n1 15.0000 0 0 3 3 0 0 0 0 0 0 1 1 4 4\n"));
  cr_expect_not_null(
    strstr(text, "# summed over snapshots: input 0 0 galaxies 6 6 igm 0 0 output 0 0 wait 0 0 other 2 2 total 8 8\n"));
  cr_expect_not_null(strstr(text, "# finish (closing files and writing the master file): max 0.5, mean 0.5\n"));

  remove(fname);
  rmdir(dir);
}
