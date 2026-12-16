"""ToF sensorlerini OLC: her sensoru bilinen mesafelerden bir duvara tutup ham okumalari kaydet.

Neden? Her sensor biraz farkli olcer:
  - biri hep birkac cm fazla/eksik der (sapma, "bias"),
  - biri digerinden daha titrek olur (standart sapma, "noise"),
  - bazen hic olcemez ya da sacma bir deger verir ("dropout", "spike").
Bu betik bunlari SAYIYA cevirir. Sonra tof_fit.py:
  1) arabaya her sensor icin duzeltme yazar (tof_calibration.json, hardware.py okur),
  2) egitime "en kotu sensorun" gurultusunu verir (tof_noise.json, train_multi.py --noise).

Kullanim (arabada, motor calismaz):
  ~/carenv/bin/python tof_measure.py --car car1
  ~/carenv/bin/python tof_measure.py --car car1 --sensors orta --distances 10,30   # sadece bir kismini tekrar olc

Duzenek: duz, MAT bir yuzey (beyaz karton ya da arena duvari). Mesafeyi SENSORUN ON YUZUNDEN cetvelle
olc. Her olcumde o sensor duvara DIK baksin (sol sensor +30 derece baktigi icin arabayi 30 derece cevir).
Cikti: tof_<car>.csv (her satir bir ham okuma). Ayni dosyaya eklenir, eski olcumler silinmez.
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

NAMES = ('sol', 'orta', 'sag')
DEFAULT_DISTANCES = '10,20,40,70,100,150'   # cm


def collect(tof, idx, samples, period=0.06):
    """Bir sensorden `samples` tane ham okuma (m, gecersizse None)."""
    out = []
    for _ in range(samples):
        out.append(tof.read_raw()[idx])
        time.sleep(period)        # sensorun yeni olcum yapmasina zaman ver (~16 Hz)
    return out


def summary(values, true_m):
    ok = [v for v in values if v is not None]
    drop = 1 - len(ok) / len(values)
    if len(ok) < 2:
        return f'gecerli okuma yok (dropout %{drop * 100:.0f})'
    mean, std = statistics.mean(ok), statistics.stdev(ok)
    return (f'ortalama {mean * 100:6.1f} cm (hata {(mean - true_m) * 100:+5.1f} cm), '
            f'std {std * 100:4.1f} cm, dropout %{drop * 100:.0f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--car', required=True, help='araba adi (car1, car2...)')
    p.add_argument('--sensors', default='sol,orta,sag')
    p.add_argument('--distances', default=DEFAULT_DISTANCES, help='cm, virgulle')
    p.add_argument('--samples', type=int, default=100, help='her mesafede kac okuma')
    p.add_argument('--out', default=None, help='CSV (varsayilan: tof_<car>.csv)')
    a = p.parse_args()

    from hardware import ToFArray
    out = Path(a.out or f'tof_{a.car}.csv')
    new_file = not out.exists()
    sensors = [s.strip() for s in a.sensors.split(',')]
    distances = [float(d) for d in a.distances.split(',')]

    tof = ToFArray()
    try:
        with out.open('a', newline='') as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(['car', 'sensor', 'true_m', 'raw_m'])
            for name in sensors:
                idx = NAMES.index(name)
                for cm in distances:
                    input(f'\n[{name}] sensoru duvara DIK, on yuzu duvardan {cm:.0f} cm. Hazir olunca Enter...')
                    values = collect(tof, idx, a.samples)
                    for v in values:
                        w.writerow([a.car, name, f'{cm / 100:.3f}', '' if v is None else f'{v:.4f}'])
                    f.flush()
                    print(f'  {name} @ {cm:.0f} cm: {summary(values, cm / 100)}')
    except KeyboardInterrupt:
        print('\nYarida kesildi. Bitmis olcumler kaydedildi.')
    finally:
        tof.close()
    print(f'\nKaydedildi: {out}\nSonra: python3 tof_fit.py {out} --car {a.car}')


if __name__ == '__main__':
    main()
