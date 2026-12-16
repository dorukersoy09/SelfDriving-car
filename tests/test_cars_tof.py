"""cars/: ToF olcum -> duzeltme -> egitim gurultusu zinciri (donanim gerekmez).

Sahte iki araba uretir: her sensorun bilinen bir sapmasi, titremesi ve dropout'u var.
tof_fit.py bunlari geri bulmali, hardware.py duzeltmeyi dogru uygulamali,
multi_arena.py olculmus gurultuyle calismali ve noise verilmezse eskisi gibi davranmali.
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAR = ROOT / 'cars' / 'car'
MULTI = ROOT / 'cars' / 'training' / 'multi_car'
sys.path[:0] = [str(CAR), str(MULTI), str(ROOT / 'pai_gym')]

import hardware  # noqa: E402
from multi_arena import MultiArena  # noqa: E402

# (araba, sensor): (scale, offset, std, dropout)  okunan = (gercek - offset) / scale + gurultu
TRUTH = {('car1', 'sol'): (1.00, -0.020, 0.004, 0.00),
         ('car1', 'orta'): (1.05, 0.000, 0.008, 0.02),
         ('car1', 'sag'): (0.97, 0.010, 0.006, 0.00),
         ('car2', 'sol'): (1.00, 0.030, 0.015, 0.05),
         ('car2', 'orta'): (1.00, 0.000, 0.005, 0.00),
         ('car2', 'sag'): (1.02, -0.010, 0.010, 0.01)}


def make_csvs(tmp):
    rng = np.random.default_rng(0)
    paths = []
    for car in ('car1', 'car2'):
        p = Path(tmp) / f'tof_{car}.csv'
        with p.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['car', 'sensor', 'true_m', 'raw_m'])
            for (c, name), (scale, offset, std, drop) in TRUTH.items():
                if c != car:
                    continue
                for true in (0.1, 0.2, 0.4, 0.7, 1.0):
                    for _ in range(200):
                        raw = (true - offset) / scale + rng.normal(0, std / scale)
                        w.writerow([car, name, true, '' if rng.random() < drop else f'{raw:.4f}'])
        paths.append(p)
    return paths


def test_fit_recovers_sensors():
    with tempfile.TemporaryDirectory() as tmp:
        c1, c2 = make_csvs(tmp)
        cal, noise = Path(tmp) / 'cal.json', Path(tmp) / 'noise.json'
        subprocess.run([sys.executable, str(CAR / 'tof_fit.py'), str(c1), str(c2), '--car', 'car1',
                        '--car-out', str(cal), '--noise-out', str(noise)],
                       check=True, capture_output=True, cwd=tmp)
        car = json.loads(cal.read_text())
        assert [s['name'] for s in car['sensors']] == ['sol', 'orta', 'sag']
        for s in car['sensors']:
            scale, offset, std, _ = TRUTH[('car1', s['name'])]
            assert abs(s['scale'] - scale) < 0.01, s
            assert abs(s['offset'] - offset) < 0.005, s
        cfg = json.loads(noise.read_text())
        assert cfg['noise_base_m'][1] >= 0.015                 # en titrek sensor (car2 sol) kapsanmali
        assert cfg['dropout'][1] >= 0.04 * 1.2                 # en cok olcemeyen (~%5) + pay
        assert cfg['filter'] == hardware.TOF_FILTER
        # hardware.py bu dosyayi okuyabilmeli
        assert hardware.load_tof_calibration(cal)[1] == (car['sensors'][1]['scale'], car['sensors'][1]['offset'])
    print('ok fit_recovers_sensors')


def test_hardware_correction_and_filter():
    assert hardware.correct_range(None) == hardware.TOF_MAX            # gecersiz okuma
    assert hardware.correct_range(3.0) == hardware.TOF_MAX             # TOF_LIMIT'ten uzak
    assert abs(hardware.correct_range(0.5, 1.1, -0.02) - 0.53) < 1e-9
    f = hardware.RangeFilter(3)
    out = [f.update(x) for x in (0.50, 0.51, 4.0, 0.52, 0.50)]
    assert out[2] == 0.51 and max(out[2:]) < 1.0, out             # tek 4 m spike'i elenir
    assert hardware.load_tof_calibration('/yok/boyle/dosya.json') == [(1.0, 0.0)] * 3
    print('ok hardware_correction_and_filter')


def run_arena(noise, steps=300):
    arena = MultiArena(seed=3, noise=noise)
    rng = np.random.default_rng(0)
    obs = []
    for _ in range(steps):
        res = arena.step(rng.integers(0, 5, size=2))
        obs.append(np.concatenate([r[0] for r in res]))
    return np.array(obs), arena


def test_arena_with_measured_noise():
    cfg = {'noise_base_m': [0.004, 0.02], 'noise_rel': [0.0, 0.02], 'bias_m': 0.02,
           'dropout': [0.0, 0.06], 'spike': [0.0, 0.02], 'filter': 3, 'limit_m': 2.0}
    noisy, arena = run_arena(cfg)
    assert noisy.shape == (300, 18) and np.all((noisy >= 0) & (noisy <= 1))
    stds = np.array([c.noise.base for c in arena.cars])
    assert stds.shape == (2, 3) and len(set(stds.ravel())) == 6       # her sensor ayri kisilik
    a, _ = run_arena(None)
    b, _ = run_arena(None)
    assert np.array_equal(a, b) and not np.array_equal(a, noisy)
    print('ok arena_with_measured_noise')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
