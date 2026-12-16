"""tof_measure.py olcumlerinden (1) araba icin sensor duzeltmesi, (2) egitim icin gurultu ayari uret.

Sadece Python'un kendi kutuphanelerini kullanir: arabada da laptopta da calisir.

  # Arabada: bu arabanin duzeltmesini yaz (hardware.py acilista okur)
  python3 tof_fit.py tof_car1.csv --car car1                  # -> tof_calibration.json

  # Laptopta: IKI arabanin olcumlerini birlestir, egitim gurultusunu yaz
  python3 tof_fit.py tof_car1.csv tof_car2.csv --noise-out ../training/multi_car/tof_noise.json

"Ortak zemin" fikri: sensorleri birbirine benzetmeye calismak yerine
  - her sensorun SAPMASINI arabada duzeltiriz (scale * okunan + offset),
  - geriye kalan TITREMEyi (std), olcemedigi anlari (dropout) ve sacma okumalari (spike)
    egitime veririz: simulasyon her bolumde her sensor icin bu araliktan rastgele bir deger secer.
    Boylece tek bir beyin, en iyi sensorden en kotusune kadar hepsiyle calismayi ogrenir.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from hardware import TOF_FILTER, TOF_LIMIT

NAMES = ('sol', 'orta', 'sag')
SPIKE_M = 0.10         # m: o mesafedeki ortancadan bu kadar uzak okuma = "sacma okuma" (spike)
MIN_VALID = 10         # bir mesafeyi kullanmak icin en az bu kadar gecerli okuma
MARGIN = 1.25          # egitimde en kotu olculenden %25 daha kotusunu de goster (guvenli taraf)


def read_csv(paths):
    """{(car, sensor): {true_m: [ham okumalar (m) ya da None]}}"""
    data = defaultdict(lambda: defaultdict(list))
    for path in paths:
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                raw = row['raw_m'].strip()
                data[(row['car'], row['sensor'])][float(row['true_m'])].append(float(raw) if raw else None)
    return data


def line_fit(xs, ys):
    """En kucuk kareler: y = a * x + b. Tek nokta varsa a = 1."""
    if len(xs) < 2:
        return 1.0, (ys[0] - xs[0]) if xs else 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 1.0, my - mx
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return a, my - a * mx


def analyse(by_distance):
    """Bir sensorun tum olcumleri -> duzeltme + gurultu ozeti (sozluk)."""
    usable = {}                                       # yeterince gecerli okumasi olan mesafeler
    total = invalid = 0
    for true_m, values in sorted(by_distance.items()):
        if true_m > TOF_LIMIT:
            continue                                  # arabada zaten "bos" sayiliyor
        ok = [v for v in values if v is not None]
        total += len(values)
        invalid += len(values) - len(ok)
        if len(ok) >= MIN_VALID and len(ok) >= len(values) / 2:
            usable[true_m] = ok

    if not usable:
        return None
    # 1) Duzeltme: her mesafenin ORTANCASI ile (spike'lar ortancayi bozmaz) dogru mesafeyi eslestir
    trues = list(usable)
    medians = [statistics.median(usable[t]) for t in trues]
    scale, offset = line_fit(medians, trues)

    # 2) Duzeltmeden sonra geriye kalan: titreme (std), kalan sapma, spike orani
    points, spikes, n_ok = [], 0, 0
    for t, ok in usable.items():
        c = [scale * v + offset for v in ok]
        mid = statistics.median(c)
        good = [x for x in c if abs(x - mid) <= SPIKE_M]
        spikes += len(c) - len(good)
        n_ok += len(c)
        std = statistics.stdev(good) if len(good) > 1 else 0.0
        points.append({'true_m': t, 'mean_m': round(statistics.mean(good), 4),
                       'raw_mean_m': round(statistics.mean(ok), 4),
                       'std_m': round(std, 4), 'bias_m': round(statistics.mean(good) - t, 4),
                       'n': len(by_distance[t]), 'valid': len(ok)})

    # 3) Titreme mesafeyle buyur mu? std = taban + oran * mesafe
    rel, base = line_fit([p['true_m'] for p in points], [p['std_m'] for p in points]) if len(points) > 1 \
        else (0.0, points[0]['std_m'])
    if rel < 0 or base < 0:                           # anlamsiz egim: duz ortalama kullan
        rel, base = 0.0, statistics.mean(p['std_m'] for p in points)

    return {'scale': round(scale, 4), 'offset': round(offset, 4),
            'noise_base_m': round(base, 4), 'noise_rel': round(rel, 4),
            'dropout': round(invalid / total, 4) if total else 0.0,
            'spike': round(spikes / n_ok, 4) if n_ok else 0.0,
            'max_bias_m': round(max(abs(p['bias_m']) for p in points), 4),
            'max_range_m': max(usable),
            'points': points}


def print_table(results):
    print(f"{'araba':6} {'sensor':6} {'duzeltme':>22} {'std taban':>10} {'std/m':>7} "
          f"{'kalan sapma':>11} {'dropout':>8} {'spike':>6}")
    for (car, name), r in results.items():
        if r is None:
            print(f'{car:6} {name:6}  yeterli gecerli okuma yok!')
            continue
        print(f"{car:6} {name:6} {r['scale']:>8.3f}*x {r['offset'] * 100:+6.1f} cm "
              f"{r['noise_base_m'] * 100:>7.1f} cm {r['noise_rel']:>7.3f} {r['max_bias_m'] * 100:>8.1f} cm "
              f"{r['dropout'] * 100:>7.1f}% {r['spike'] * 100:>5.1f}%")


def training_noise(results, sources):
    """Tum sensorlerden egitim araligi: en iyiden en kotunun %25 fazlasina."""
    rs = [r for r in results.values() if r]
    hi = lambda key: max(r[key] for r in rs) * MARGIN
    lo = lambda key: min(r[key] for r in rs)
    return {
        'aciklama': 'tof_fit.py uretti. Egitimde her bolum, her sensor icin bu araliklardan rastgele secilir.',
        'source': [Path(s).name for s in sources],
        'noise_base_m': [round(lo('noise_base_m'), 4), round(max(hi('noise_base_m'), 0.005), 4)],
        'noise_rel': [round(lo('noise_rel'), 4), round(hi('noise_rel'), 4)],
        'bias_m': round(max(hi('max_bias_m'), 0.01), 4),
        'dropout': [0.0, round(hi('dropout'), 4)],
        'spike': [0.0, round(hi('spike'), 4)],
        'filter': TOF_FILTER,
        'limit_m': TOF_LIMIT,
        'sensors': {f'{c}/{n}': {k: v for k, v in r.items() if k != 'points'}
                    for (c, n), r in results.items() if r},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', nargs='+', help='tof_measure.py ciktilari')
    p.add_argument('--car', help='bu arabanin duzeltmesini --car-out dosyasina yaz')
    p.add_argument('--car-out', default=str(Path(__file__).resolve().parent / 'tof_calibration.json'))
    p.add_argument('--noise-out', help='egitim gurultu dosyasi (or. ../training/multi_car/tof_noise.json)')
    a = p.parse_args()

    data = read_csv(a.csv)
    order = lambda key: (key[0], NAMES.index(key[1]) if key[1] in NAMES else 9)
    results = {key: analyse(data[key]) for key in sorted(data, key=order)}
    print_table(results)

    if a.car:
        sensors = []
        for name in NAMES:
            r = results.get((a.car, name))
            if r is None:
                print(f'UYARI: {a.car}/{name} olculmemis ya da gecersiz: duzeltme yok (1, 0).')
                r = {'scale': 1.0, 'offset': 0.0}
            sensors.append({'name': name, **r})
        Path(a.car_out).write_text(json.dumps({'car': a.car, 'sensors': sensors}, indent=1, ensure_ascii=False))
        print(f'\nAraba duzeltmesi: {a.car_out}  (hardware.py yanindaysa acilista okunur)')
    if a.noise_out:
        Path(a.noise_out).write_text(json.dumps(training_noise(results, a.csv), indent=1, ensure_ascii=False))
        print(f'Egitim gurultusu: {a.noise_out}  (train_multi.py --noise {a.noise_out})')


if __name__ == '__main__':
    main()
