#include "bms_ekf.h"

#include <math.h>
#include <stdio.h>

#define SAMPLE_COUNT 1200
#define TABLE_SIZE 21

static double pseudo_noise(int k) {
    return 0.003 * sin(0.73 * (double)k) + 0.0015 * sin(0.17 * (double)k);
}

int main(void) {
    double soc_table[TABLE_SIZE];
    double ocv_table[TABLE_SIZE];
    BmsOcvTable ocv;
    BmsBatteryParams params = {50.0, 0.995, 0.006, 0.004, 2400.0, 0.0025, 18000.0};
    BmsEkf ekf;
    BmsEkfOutput output;
    const double p0[3] = {0.15 * 0.15, 0.05 * 0.05, 0.05 * 0.05};
    const double q[3] = {1e-8, 2e-6, 2e-6};
    double true_soc = 0.82;
    double true_v1 = 0.0;
    double true_v2 = 0.0;
    double squared_error_sum = 0.0;
    int i;

    for (i = 0; i < TABLE_SIZE; ++i) {
        const double s = (double)i / (double)(TABLE_SIZE - 1);
        soc_table[i] = s;
        ocv_table[i] = 3.02 + 1.08 * s + 0.055 * tanh((s - 0.10) * 18.0) -
                       0.020 * tanh((s - 0.88) * 20.0) + 0.018 * sin(3.141592653589793 * s);
    }
    ocv.soc = soc_table;
    ocv.ocv_v = ocv_table;
    ocv.length = TABLE_SIZE;

    if (bms_ekf_init(&ekf, &params, ocv, 0.66, p0, q, 0.008 * 0.008) != 0) {
        fprintf(stderr, "Failed to initialize EKF.\n");
        return 1;
    }

    for (i = 0; i < SAMPLE_COUNT; ++i) {
        const double current = 18.0 + 12.0 * sin((double)i / 30.0) +
                               ((i % 190) < 15 ? 35.0 : 0.0) -
                               ((i % 270) > 245 ? 25.0 : 0.0);
        const double a1 = exp(-1.0 / (params.r1_ohm * params.c1_f));
        const double a2 = exp(-1.0 / (params.r2_ohm * params.c2_f));
        const double measured_voltage = bms_ocv_lookup(&ocv, true_soc) - params.r0_ohm * current -
                                        true_v1 - true_v2 + pseudo_noise(i);
        const double reference_soc = true_soc;
        if (bms_ekf_step(&ekf, current, measured_voltage, 1.0, &output) != 0) {
            fprintf(stderr, "EKF failed at sample %d.\n", i);
            return 2;
        }
        squared_error_sum += (output.soc - reference_soc) * (output.soc - reference_soc);

        true_soc = bms_clamp(
            true_soc - params.coulombic_efficiency * current / (3600.0 * params.capacity_ah),
            0.0,
            1.0);
        true_v1 = a1 * true_v1 + params.r1_ohm * (1.0 - a1) * current;
        true_v2 = a2 * true_v2 + params.r2_ohm * (1.0 - a2) * current;
    }

    printf("C EKF demo completed.\n");
    printf("Final reference SOC : %.6f\n", true_soc);
    printf("Final estimated SOC : %.6f\n", output.soc);
    printf("SOC RMSE             : %.3f %%SOC\n", 100.0 * sqrt(squared_error_sum / SAMPLE_COUNT));
    return 0;
}
