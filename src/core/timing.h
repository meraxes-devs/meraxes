#ifndef TIMING_H
#define TIMING_H

//! Phases of a snapshot whose wall-clock time Meraxes records. Time is charged to the phase
//! on top of a stack, so a nested phase (reading a grid inside the IGM calculation) pauses
//! the one that encloses it.
typedef enum timing_phase_t
{
  TIMING_OTHER,    //!< bookkeeping outside the phases below
  TIMING_INPUT,    //!< reading merger trees and density/velocity grids
  TIMING_GALAXIES, //!< galaxy physics and matching galaxies to haloes
  TIMING_IGM,      //!< source grids, ionization, heating, 21-cm statistics, feedback onto galaxies
  TIMING_OUTPUT,   //!< writing galaxies and grids
  TIMING_WAIT,     //!< waiting for the slowest rank at phase boundaries (load imbalance)
  TIMING_N_PHASES
} timing_phase_t;

#ifdef __cplusplus
extern "C"
{
#endif

  void timing_start_run(void);
  void timing_begin_loop(void);
  void timing_push(timing_phase_t phase);
  void timing_pop(void);
  void timing_sync(void);
  void timing_end_snapshot(int snapshot);
  void timing_end_loop(void);

  // For tests: replace the clock (MPI_Wtime by default) and read this snapshot's seconds.
  void timing_set_clock(double (*clock)(void));
  const double* timing_snapshot_seconds(void);

#ifdef __cplusplus
}
#endif

#endif
