#ifndef EMISSION_LINES_H
#define EMISSION_LINES_H

#include "meraxes.h"

#define COLD_GAS_SOUND_SPEED_CMS_SQ 1e12 // [cm^2/s^2]
// [O III] Einstein coefficients [1/s] from the NIST Atomic Spectra Database (M1 + E2
// where both are listed), with levels 1 = 3P1, 2 = 3P2, 3 = 1D2 and 4 = 1S0.
#define LOIII_A31 (6.21e-3 + 4.57e-6)        // 1D2 -> 3P1, [O III] 4959
#define LOIII_A32 (1.81e-2 + 3.52e-5)        // 1D2 -> 3P2, [O III] 5007
#define LOIII_A41 2.15e-1                    // 1S0 -> 3P1, [O III] 2321
#define LOIII_A43 1.71                       // 1S0 -> 1D2, [O III] 4363
#define nu32 (SPEED_OF_LIGHT * 1e8 / 5008.0) // Hz
// Fraction of 1D2 decays that emit [O III] 5007.
#define LOIII_BRANCHING_RATIO (LOIII_A32 / (LOIII_A32 + LOIII_A31))
// (O/H)_sun / Z_sun, with 12 + log(O/H)_sun = 8.69.
#define LOIII_OXYGEN_ABUNDANCE_OVER_Z_SUN (pow(10.0, 8.69 - 12.0) / Z_SUN)
// Collisional excitation prefactor sqrt(2 pi hbar^4 / (k m_e^3)) = 8.63e-6 cm^3 s^-1 K^1/2.
#define LOIII_EXCITATION_PREFACTOR (sqrt(2.0 * M_PI * pow(HBAR_SI, 4) / (BOLTZMANN_SI * pow(ELECTRON_MASS_SI, 3))) * 1e6)

#ifdef __cplusplus
extern "C"
{
#endif

  double oiii_electron_temperature(double metallicity);
  double case_b_recombination_coefficient(double temperature);
  double oiii_excitation_rate(double temperature);
  void compute_LOIII(struct galaxy_t* gal, double sfr, double metallicity, int snapshot);

#ifdef __cplusplus
}
#endif

#endif
