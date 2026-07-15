# Validation record

The repository was validated in a clean Linux build environment on 2026-07-15.

## Python workflow

Command:

```bash
python run_demo.py --regenerate-data
pytest -q
```

Observed results on the bundled deterministic synthetic dataset:

- HPPC voltage-fit RMSE: approximately 2.53 mV
- EKF SOC RMSE: approximately 0.18 %SOC
- EKF SOC MAE: approximately 0.04 %SOC
- Samples within ±3 %SOC: approximately 99.92%
- Python tests: 5 passed

The maximum error occurs during the deliberately large initial-SOC mismatch and rapidly converges. These values are reproducible with the default random seed, but they describe synthetic data only and are not a claim about real-cell accuracy.

## C workflow

Command:

```bash
cmake -S c -B c/build -DCMAKE_BUILD_TYPE=Release
cmake --build c/build
ctest --test-dir c/build --output-on-failure
./c/build/bms_ekf_demo
```

Observed results:

- CTest: 1/1 passed
- Standalone C demo SOC RMSE: approximately 0.36 %SOC

## Scope

The checks cover compilation, numerical execution, SOC bounds, OCV interpolation, EKF convergence, parameter-identification voltage fit, and Python/C unit tests. MATLAB execution was not validated because MATLAB is not installed in the build environment.
