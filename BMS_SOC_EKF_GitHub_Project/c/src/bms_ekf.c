#include "bms_ekf.h"

#include <math.h>
#include <string.h>

#define BMS_STATE_DIM 3
#define BMS_EPSILON 1e-12

static int is_positive_finite(double value) {
    return isfinite(value) && value > 0.0;
}

double bms_clamp(double value, double lower, double upper) {
    if (value < lower) {
        return lower;
    }
    if (value > upper) {
        return upper;
    }
    return value;
}

static size_t find_interval(const BmsOcvTable *table, double soc) {
    size_t low = 0U;
    size_t high = table->length - 1U;
    while (high - low > 1U) {
        const size_t mid = low + (high - low) / 2U;
        if (table->soc[mid] <= soc) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return low;
}

double bms_ocv_lookup(const BmsOcvTable *table, double soc) {
    size_t i;
    double ratio;
    double clamped_soc;
    if (table == NULL || table->soc == NULL || table->ocv_v == NULL || table->length < 2U) {
        return NAN;
    }
    clamped_soc = bms_clamp(soc, table->soc[0], table->soc[table->length - 1U]);
    i = find_interval(table, clamped_soc);
    ratio = (clamped_soc - table->soc[i]) / (table->soc[i + 1U] - table->soc[i]);
    return table->ocv_v[i] + ratio * (table->ocv_v[i + 1U] - table->ocv_v[i]);
}

double bms_ocv_derivative(const BmsOcvTable *table, double soc) {
    size_t i;
    double clamped_soc;
    double slope;
    if (table == NULL || table->soc == NULL || table->ocv_v == NULL || table->length < 2U) {
        return NAN;
    }
    clamped_soc = bms_clamp(soc, table->soc[0], table->soc[table->length - 1U]);
    i = find_interval(table, clamped_soc);
    slope = (table->ocv_v[i + 1U] - table->ocv_v[i]) / (table->soc[i + 1U] - table->soc[i]);
    return slope > 1e-5 ? slope : 1e-5;
}

int bms_ekf_init(
    BmsEkf *ekf,
    const BmsBatteryParams *params,
    BmsOcvTable ocv,
    double initial_soc,
    const double initial_p_diag[3],
    const double q_diag[3],
    double voltage_variance) {
    size_t i;
    if (ekf == NULL || params == NULL || initial_p_diag == NULL || q_diag == NULL) {
        return -1;
    }
    if (!is_positive_finite(params->capacity_ah) || !is_positive_finite(params->r0_ohm) ||
        !is_positive_finite(params->r1_ohm) || !is_positive_finite(params->c1_f) ||
        !is_positive_finite(params->r2_ohm) || !is_positive_finite(params->c2_f) ||
        !is_positive_finite(params->coulombic_efficiency) || params->coulombic_efficiency > 1.0 ||
        !is_positive_finite(voltage_variance) || ocv.soc == NULL || ocv.ocv_v == NULL || ocv.length < 2U) {
        return -2;
    }
    memset(ekf, 0, sizeof(*ekf));
    ekf->params = *params;
    ekf->ocv = ocv;
    ekf->x[0] = bms_clamp(initial_soc, 0.0, 1.0);
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        if (initial_p_diag[i] < 0.0 || q_diag[i] < 0.0 || !isfinite(initial_p_diag[i]) || !isfinite(q_diag[i])) {
            return -3;
        }
        ekf->p[i][i] = initial_p_diag[i];
        ekf->q_diag[i] = q_diag[i];
    }
    ekf->voltage_variance = voltage_variance;
    return 0;
}

int bms_ekf_update(BmsEkf *ekf, double current_a, double measured_voltage_v, BmsEkfOutput *output) {
    double h[BMS_STATE_DIM];
    double ph_t[BMS_STATE_DIM] = {0.0, 0.0, 0.0};
    double k_gain[BMS_STATE_DIM];
    double a_matrix[BMS_STATE_DIM][BMS_STATE_DIM];
    double temp[BMS_STATE_DIM][BMS_STATE_DIM] = {{0.0}};
    double p_new[BMS_STATE_DIM][BMS_STATE_DIM] = {{0.0}};
    double predicted_voltage;
    double innovation;
    double innovation_variance;
    size_t i;
    size_t j;
    size_t k;

    if (ekf == NULL || output == NULL || !isfinite(current_a) || !isfinite(measured_voltage_v)) {
        return -1;
    }
    h[0] = bms_ocv_derivative(&ekf->ocv, ekf->x[0]);
    h[1] = -1.0;
    h[2] = -1.0;
    predicted_voltage = bms_ocv_lookup(&ekf->ocv, ekf->x[0]) - ekf->params.r0_ohm * current_a - ekf->x[1] - ekf->x[2];
    if (!isfinite(predicted_voltage) || !isfinite(h[0])) {
        return -2;
    }

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            ph_t[i] += ekf->p[i][j] * h[j];
        }
    }
    innovation_variance = ekf->voltage_variance;
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        innovation_variance += h[i] * ph_t[i];
    }
    if (!isfinite(innovation_variance) || innovation_variance <= BMS_EPSILON) {
        return -3;
    }

    innovation = measured_voltage_v - predicted_voltage;
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        k_gain[i] = ph_t[i] / innovation_variance;
        ekf->x[i] += k_gain[i] * innovation;
    }
    ekf->x[0] = bms_clamp(ekf->x[0], 0.0, 1.0);

    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            a_matrix[i][j] = (i == j ? 1.0 : 0.0) - k_gain[i] * h[j];
        }
    }
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            for (k = 0U; k < BMS_STATE_DIM; ++k) {
                temp[i][j] += a_matrix[i][k] * ekf->p[k][j];
            }
        }
    }
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            for (k = 0U; k < BMS_STATE_DIM; ++k) {
                p_new[i][j] += temp[i][k] * a_matrix[j][k];
            }
            p_new[i][j] += k_gain[i] * ekf->voltage_variance * k_gain[j];
        }
    }
    memcpy(ekf->p, p_new, sizeof(p_new));

    output->soc = ekf->x[0];
    output->v1_v = ekf->x[1];
    output->v2_v = ekf->x[2];
    output->predicted_voltage_v = predicted_voltage;
    output->innovation_v = innovation;
    output->innovation_variance = innovation_variance;
    return 0;
}

int bms_ekf_predict(BmsEkf *ekf, double current_a, double dt_s) {
    double factor[BMS_STATE_DIM];
    double a1;
    double a2;
    size_t i;
    size_t j;
    if (ekf == NULL || !isfinite(current_a) || !is_positive_finite(dt_s)) {
        return -1;
    }
    a1 = exp(-dt_s / (ekf->params.r1_ohm * ekf->params.c1_f));
    a2 = exp(-dt_s / (ekf->params.r2_ohm * ekf->params.c2_f));
    ekf->x[0] -= ekf->params.coulombic_efficiency * current_a * dt_s /
                   (3600.0 * ekf->params.capacity_ah);
    ekf->x[0] = bms_clamp(ekf->x[0], 0.0, 1.0);
    ekf->x[1] = a1 * ekf->x[1] + ekf->params.r1_ohm * (1.0 - a1) * current_a;
    ekf->x[2] = a2 * ekf->x[2] + ekf->params.r2_ohm * (1.0 - a2) * current_a;

    factor[0] = 1.0;
    factor[1] = a1;
    factor[2] = a2;
    for (i = 0U; i < BMS_STATE_DIM; ++i) {
        for (j = 0U; j < BMS_STATE_DIM; ++j) {
            ekf->p[i][j] *= factor[i] * factor[j];
        }
        ekf->p[i][i] += ekf->q_diag[i];
    }
    return 0;
}

int bms_ekf_step(
    BmsEkf *ekf,
    double current_a,
    double measured_voltage_v,
    double dt_s,
    BmsEkfOutput *output) {
    int status = bms_ekf_update(ekf, current_a, measured_voltage_v, output);
    if (status != 0) {
        return status;
    }
    return bms_ekf_predict(ekf, current_a, dt_s);
}
