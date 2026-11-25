"""Pruebas unitarias para el cálculo FinOps de scripts/finops.py."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

FINOPS_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'finops.py'


def load_finops_module():
    spec = importlib.util.spec_from_file_location('finops', FINOPS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


finops = load_finops_module()


def sample_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                'motor': 'onnx',
                'usuarios': 100,
                'rps_prediccion': 50.0,
                'filas_s': 160.0,
                'p95_ms': 25.0,
                'error_pct': 0.0,
                'cpu_pct': 35.0,
                'mem_mb': 124.0,
            },
            {
                'motor': 'onnx',
                'usuarios': 400,
                'rps_prediccion': 189.0,
                'filas_s': 616.0,
                'p95_ms': 43.0,
                'error_pct': 0.0,
                'cpu_pct': 78.0,
                'mem_mb': 133.0,
            },
            {
                'motor': 'sklearn',
                'usuarios': 50,
                'rps_prediccion': 24.0,
                'filas_s': 83.0,
                'p95_ms': 150.0,
                'error_pct': 0.0,
                'cpu_pct': 58.0,
                'mem_mb': 233.0,
            },
            {
                'motor': 'sklearn',
                'usuarios': 100,
                'rps_prediccion': 44.0,
                'filas_s': 140.0,
                'p95_ms': 525.0,
                'error_pct': 0.0,
                'cpu_pct': 84.0,
                'mem_mb': 242.0,
            },
            {
                'motor': 'sklearn',
                'usuarios': 200,
                'rps_prediccion': 60.0,
                'filas_s': 190.0,
                'p95_ms': 200.0,
                'error_pct': 1.5,
                'cpu_pct': 100.0,
                'mem_mb': 240.0,
            },
        ]
    )


def test_fargate_hour_matches_unit_prices():
    expected = 1.0 * finops.FARGATE_VCPU_H + 1.0 * finops.FARGATE_GB_H
    assert finops.fargate_hour(1.0, 1.0) == pytest.approx(expected)
    assert finops.fargate_hour(0.25, 0.5) < finops.fargate_hour(1.0, 1.0)


def test_capacity_selects_highest_step_within_slo_and_zero_errors():
    best = finops.capacity(sample_summary(), slo_p95_ms=300)
    assert set(best.index) == {'onnx', 'sklearn'}
    assert int(best.loc['onnx', 'usuarios']) == 400
    assert int(best.loc['sklearn', 'usuarios']) == 50


def test_main_writes_finops_and_scenarios_csv(tmp_path):
    summary_path = tmp_path / 'resumen.csv'
    output_path = tmp_path / 'out' / 'finops.csv'
    sample_summary().to_csv(summary_path, index=False)

    finops.main(summary=summary_path, slo_p95_ms=300, api_vcpu=1.0, api_memory_gb=1.0, output=output_path)

    assert output_path.exists()
    scenarios_path = output_path.with_name('finops_escenarios.csv')
    assert scenarios_path.exists()

    summary_out = pd.read_csv(output_path).set_index('motor')
    assert summary_out.loc['onnx', 'usd_por_millon_filas'] < summary_out.loc['sklearn', 'usd_por_millon_filas']

    scenarios_out = pd.read_csv(scenarios_path)
    high_vol = scenarios_out[
        (scenarios_out['escenario'] == 'Alto volumen (50 M filas/día)')
        & (scenarios_out['replica'] == '1.0 vCPU / 1.0 GB')
    ].set_index('motor')
    assert high_vol.loc['onnx', 'replicas'] < high_vol.loc['sklearn', 'replicas']
    assert high_vol.loc['onnx', 'usd_mes'] < high_vol.loc['sklearn', 'usd_mes']
