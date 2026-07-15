#include "bms_ekf.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

static void test_lookup_and_bounds(void) {
    const double soc[] = {0.0, 0.5, 1.0};
    const double ocv_v[] = {3.0, 3.6, 4.2};
    const BmsOcvTable table = {soc, ocv_v, 3U};
    assert(fabs(bms_ocv_lookup(&table, 0.25) - 3.3) < 1e-12);
    assert(fabs(bms_ocv_lookup(&table, -1.0) - 3.0) < 1e-12);
    assert(fabs(bms_ocv_lookup(&table, 2.0) - 4.2) < 1e-12);
}

static void test_ekf_convergence(void) {
    const double soc_table[] = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
    const double ocv_table[] = {3.00, 3.23, 3.46, 3.69, 3.92, 4.15};
    const BmsOcvTable ocv = {soc_table, ocv_table, 6U};
    const BmsBatteryParams params = {50.0, 0.995, 0.006, 0.004, 2400.0, 0.0025, 18000.0};
    const double p0[3] = {0.15 * 0.15, 0.05 * 0.05, 0.05 * 0.05};
    const double q[3] = {1e-8, 2e-6, 2e-6};
    BmsEkf ekf;
    BmsEkfOutput output;
    double true_soc = 0.80;
    double true_v1 = 0.0;
    double true_v2 = 0.0;
    int k;

    assert(bms_ekf_init(&ekf, &params, ocv, 0.62, p0, q, 0.008 * 0.008) == 0);
    for (k = 0; k < 900; ++k) {
        const double current = 20.0 + 8.0 * sin((double)k / 25.0);
        const double a1 = exp(-1.0 / (params.r1_ohm * params.c1_f));
        const double a2 = exp(-1.0 / (params.r2_ohm * params.c2_f));
        const double voltage = bms_ocv_lookup(&ocv, true_soc) - params.r0_ohm * current - true_v1 - true_v2;
        assert(bms_ekf_step(&ekf, current, voltage, 1.0, &output) == 0);
        true_soc = bms_clamp(true_soc - params.coulombic_efficiency * current /
                            (3600.0 * params.capacity_ah), 0.0, 1.0);
        true_v1 = a1 * true_v1 + params.r1_ohm * (1.0 - a1) * current;
        true_v2 = a2 * true_v2 + params.r2_ohm * (1.0 - a2) * current;
    }
    assert(output.soc >= 0.0 && output.soc <= 1.0);
    assert(fabs(output.soc - true_soc) < 0.025);
}

int main(void) {
    test_lookup_and_bounds();
    test_ekf_convergence();
    puts("All C BMS EKF tests passed.");
    return 0;
}
