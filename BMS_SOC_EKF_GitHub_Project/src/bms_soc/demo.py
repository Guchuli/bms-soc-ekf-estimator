"""Command-line workflow for data generation, identification and EKF validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import generate_demo_dataset
from .ekf import SocEKF
from .identification import IdentificationResult, identify_parameters, simulate_voltage
from .io import load_csv, load_json, save_json
from .metrics import compute_soc_metrics
from .model import BatteryParameters, BatteryState, SecondOrderRCModel
from .ocv import OCVModel


def _parameters_from_config(config: dict, key: str) -> BatteryParameters:
    p = config[key]
    return BatteryParameters(
        capacity_ah=float(config["capacity_ah"]),
        r0_ohm=float(p["r0_ohm"]),
        r1_ohm=float(p["r1_ohm"]),
        c1_f=float(p["c1_f"]),
        r2_ohm=float(p["r2_ohm"]),
        c2_f=float(p["c2_f"]),
        coulombic_efficiency=float(config["coulombic_efficiency"]),
    )


def _save_estimation_csv(path: Path, columns: dict[str, np.ndarray]) -> None:
    names = list(columns)
    matrix = np.column_stack([columns[name] for name in names])
    np.savetxt(path, matrix, delimiter=",", header=",".join(names), comments="", fmt="%.10g")


def _plot_results(
    results_dir: Path,
    dynamic: dict[str, np.ndarray],
    estimated_soc: np.ndarray,
    predicted_voltage: np.ndarray,
    hppc: dict[str, np.ndarray],
    identification: IdentificationResult,
    true_params: BatteryParameters,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    time_min = dynamic["time_s"] / 60.0

    plt.figure(figsize=(10, 5.5))
    if "true_soc" in dynamic:
        plt.plot(time_min, 100.0 * dynamic["true_soc"], label="Reference SOC")
    plt.plot(time_min, 100.0 * estimated_soc, label="EKF estimated SOC", linestyle="--")
    plt.xlabel("Time (min)")
    plt.ylabel("SOC (%)")
    plt.title("SOC estimation using second-order RC model and EKF")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "01_soc_estimation.png", dpi=180)
    plt.close()

    if "true_soc" in dynamic:
        error = 100.0 * (estimated_soc - dynamic["true_soc"])
        plt.figure(figsize=(10, 4.6))
        plt.plot(time_min, error, label="SOC estimation error")
        plt.axhline(3.0, linestyle="--", linewidth=1.0, label="+3% boundary")
        plt.axhline(-3.0, linestyle="--", linewidth=1.0, label="-3% boundary")
        plt.xlabel("Time (min)")
        plt.ylabel("Error (%SOC)")
        plt.title("SOC estimation error")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(results_dir / "02_soc_error.png", dpi=180)
        plt.close()

    plt.figure(figsize=(10, 5.0))
    plt.plot(time_min, dynamic["voltage_v"], label="Measured terminal voltage", linewidth=1.0)
    plt.plot(time_min, predicted_voltage, label="EKF reconstructed voltage", linewidth=1.0)
    plt.xlabel("Time (min)")
    plt.ylabel("Voltage (V)")
    plt.title("Terminal-voltage reconstruction")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "03_voltage_reconstruction.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 5.0))
    hppc_time_min = hppc["time_s"] / 60.0
    plt.plot(hppc_time_min, hppc["voltage_v"], label="HPPC measured voltage", linewidth=1.0)
    plt.plot(
        hppc_time_min,
        identification.predicted_voltage_v,
        label="Identified-model voltage",
        linewidth=1.0,
    )
    plt.xlabel("Time (min)")
    plt.ylabel("Voltage (V)")
    plt.title("HPPC parameter-identification voltage fit")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "04_parameter_identification.png", dpi=180)
    plt.close()

    labels = ["R0 (mΩ)", "R1 (mΩ)", "C1 (kF)", "R2 (mΩ)", "C2 (kF)"]
    truth = np.array(
        [
            true_params.r0_ohm * 1e3,
            true_params.r1_ohm * 1e3,
            true_params.c1_f / 1e3,
            true_params.r2_ohm * 1e3,
            true_params.c2_f / 1e3,
        ]
    )
    identified = identification.parameters
    estimate = np.array(
        [
            identified.r0_ohm * 1e3,
            identified.r1_ohm * 1e3,
            identified.c1_f / 1e3,
            identified.r2_ohm * 1e3,
            identified.c2_f / 1e3,
        ]
    )
    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(10, 5.0))
    plt.bar(x - width / 2, truth, width, label="True (synthetic data)")
    plt.bar(x + width / 2, estimate, width, label="Identified")
    plt.xticks(x, labels)
    plt.ylabel("Scaled parameter value")
    plt.title("True and identified model parameters")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "05_parameter_comparison.png", dpi=180)
    plt.close()


def _run_ekf(
    dynamic: dict[str, np.ndarray],
    parameters: BatteryParameters,
    ocv_model: OCVModel,
    config: dict,
    initial_soc: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ekf_config = config["ekf"]
    initial_covariance = np.diag(
        [
            float(ekf_config["initial_soc_std"]) ** 2,
            float(ekf_config["initial_polarization_std_v"]) ** 2,
            float(ekf_config["initial_polarization_std_v"]) ** 2,
        ]
    )
    process_noise = np.diag(
        [
            float(ekf_config["process_noise_soc"]),
            float(ekf_config["process_noise_v1"]),
            float(ekf_config["process_noise_v2"]),
        ]
    )
    voltage_variance = float(ekf_config["voltage_noise_std_v"]) ** 2
    estimator = SocEKF(
        parameters,
        ocv_model,
        BatteryState(initial_soc, 0.0, 0.0),
        initial_covariance,
        process_noise,
        voltage_variance,
    )
    time_s = dynamic["time_s"]
    dt_s = float(np.median(np.diff(time_s)))
    n = time_s.size
    estimated_soc = np.empty(n)
    predicted_voltage = np.empty(n)
    innovations = np.empty(n)
    for k in range(n):
        update = estimator.update(dynamic["voltage_v"][k], dynamic["current_a"][k])
        estimated_soc[k] = update.state.soc
        predicted_voltage[k] = update.predicted_voltage_v
        innovations[k] = update.innovation_v
        estimator.predict(dynamic["current_a"][k], dt_s)
    return estimated_soc, predicted_voltage, innovations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate-data", action="store_true", help="overwrite synthetic demo data")
    parser.add_argument("--skip-identification", action="store_true", help="use configured initial parameters")
    parser.add_argument(
        "--initial-soc",
        type=float,
        default=0.68,
        help="EKF initial SOC in [0, 1]; default intentionally contains an error",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0.0 <= args.initial_soc <= 1.0:
        raise SystemExit("--initial-soc must be in [0, 1]")

    root = Path(__file__).resolve().parents[2]
    config = load_json(root / "config" / "default_config.json")
    data_dir = root / "data"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    true_parameters = _parameters_from_config(config, "true_parameters")
    initial_guess = _parameters_from_config(config, "initial_guess")
    required_data = [data_dir / "ocv_soc.csv", data_dir / "hppc_data.csv", data_dir / "dynamic_cycle.csv"]
    if args.regenerate_data or not all(path.exists() for path in required_data):
        print("[1/4] Generating reproducible OCV, HPPC and dynamic-cycle data...")
        generate_demo_dataset(
            data_dir,
            true_parameters,
            float(config["sample_time_s"]),
            int(config["random_seed"]),
        )
    else:
        print("[1/4] Reusing existing data files.")

    ocv_model = OCVModel.from_csv(data_dir / "ocv_soc.csv")
    hppc = load_csv(data_dir / "hppc_data.csv", {"time_s", "current_a", "voltage_v"})
    dynamic = load_csv(data_dir / "dynamic_cycle.csv", {"time_s", "current_a", "voltage_v"})

    print("[2/4] Identifying second-order RC parameters from HPPC-style data...")
    if args.skip_identification:
        predicted = simulate_voltage(
            hppc["current_a"],
            float(np.median(np.diff(hppc["time_s"]))),
            float(hppc.get("true_soc", np.array([0.92]))[0]),
            initial_guess,
            ocv_model,
        )
        identification = IdentificationResult(
            parameters=initial_guess,
            voltage_rmse_v=float(np.sqrt(np.mean((predicted - hppc["voltage_v"]) ** 2))),
            optimizer_cost=float("nan"),
            optimizer_success=True,
            optimizer_message="Identification skipped by user.",
            predicted_voltage_v=predicted,
        )
    else:
        identification = identify_parameters(
            hppc["time_s"],
            hppc["current_a"],
            hppc["voltage_v"],
            float(hppc.get("true_soc", np.array([0.92]))[0]),
            initial_guess,
            ocv_model,
        )
    identified = identification.parameters
    save_json(
        results_dir / "identified_parameters.json",
        {
            **identified.to_dict(),
            "hppc_voltage_fit_rmse_v": identification.voltage_rmse_v,
            "optimizer_success": identification.optimizer_success,
            "optimizer_message": identification.optimizer_message,
        },
    )

    print("[3/4] Running EKF SOC estimator on the dynamic cycle...")
    estimated_soc, predicted_voltage, innovations = _run_ekf(
        dynamic,
        identified,
        ocv_model,
        config,
        args.initial_soc,
    )
    metrics: dict[str, float | str | bool] = {
        "hppc_voltage_fit_rmse_v": identification.voltage_rmse_v,
        "identification_success": identification.optimizer_success,
        "ekf_initial_soc": args.initial_soc,
    }
    if "true_soc" in dynamic:
        metrics.update(compute_soc_metrics(dynamic["true_soc"], estimated_soc))
    metrics["voltage_reconstruction_rmse_v"] = float(
        np.sqrt(np.mean((dynamic["voltage_v"] - predicted_voltage) ** 2))
    )
    metrics["innovation_mean_v"] = float(np.mean(innovations))
    metrics["innovation_std_v"] = float(np.std(innovations))
    save_json(results_dir / "summary.json", metrics)

    columns = {
        "time_s": dynamic["time_s"],
        "current_a": dynamic["current_a"],
        "measured_voltage_v": dynamic["voltage_v"],
        "ekf_predicted_voltage_v": predicted_voltage,
        "estimated_soc": estimated_soc,
        "innovation_v": innovations,
    }
    if "true_soc" in dynamic:
        columns["true_soc"] = dynamic["true_soc"]
        columns["soc_error"] = estimated_soc - dynamic["true_soc"]
    _save_estimation_csv(results_dir / "soc_estimation_results.csv", columns)

    print("[4/4] Saving plots and summary files...")
    _plot_results(
        results_dir,
        dynamic,
        estimated_soc,
        predicted_voltage,
        hppc,
        identification,
        true_parameters,
    )

    print("\nIdentified parameters")
    print(json.dumps(identified.to_dict(), indent=2))
    print("\nEvaluation summary")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nResults written to: {results_dir}")
    return 0
