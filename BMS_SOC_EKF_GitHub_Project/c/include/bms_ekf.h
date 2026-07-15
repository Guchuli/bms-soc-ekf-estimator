#ifndef BMS_EKF_H
#define BMS_EKF_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double capacity_ah;
    double coulombic_efficiency;
    double r0_ohm;
    double r1_ohm;
    double c1_f;
    double r2_ohm;
    double c2_f;
} BmsBatteryParams;

typedef struct {
    const double *soc;
    const double *ocv_v;
    size_t length;
} BmsOcvTable;

typedef struct {
    double x[3];            /* [SOC, U1, U2] */
    double p[3][3];         /* covariance */
    double q_diag[3];       /* process-noise diagonal */
    double voltage_variance;
    BmsBatteryParams params;
    BmsOcvTable ocv;
} BmsEkf;

typedef struct {
    double soc;
    double v1_v;
    double v2_v;
    double predicted_voltage_v;
    double innovation_v;
    double innovation_variance;
} BmsEkfOutput;

int bms_ekf_init(
    BmsEkf *ekf,
    const BmsBatteryParams *params,
    BmsOcvTable ocv,
    double initial_soc,
    const double initial_p_diag[3],
    const double q_diag[3],
    double voltage_variance);

int bms_ekf_update(BmsEkf *ekf, double current_a, double measured_voltage_v, BmsEkfOutput *output);
int bms_ekf_predict(BmsEkf *ekf, double current_a, double dt_s);
int bms_ekf_step(
    BmsEkf *ekf,
    double current_a,
    double measured_voltage_v,
    double dt_s,
    BmsEkfOutput *output);

double bms_ocv_lookup(const BmsOcvTable *table, double soc);
double bms_ocv_derivative(const BmsOcvTable *table, double soc);
double bms_clamp(double value, double lower, double upper);

#ifdef __cplusplus
}
#endif

#endif
