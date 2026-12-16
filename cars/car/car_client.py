"""Araba istemcisi: sensorleri sunucuya yollar, sunucudan gelen surus komutlarini uygular.

Araba "govde", sunucu "beyin". Araba kendi basina karar vermez (random modu ve guvenlik freni haric).

Protokol (yalcins/physical-ai deposundaki pai_robot/udp.py ile AYNI, sadece "g" ve "yaw" eklendi):
  tek UDP datagram = tek JSON, port 5005
  sunucu -> araba : {"cmd": "drive", "v": 0.2, "w": 0.0}       v m/s, w rad/s (sola donus +)
                    {"cmd": "stop"}
                    {"cmd": "mode", "mode": "remote" | "random"}
                    {"cmd": "ping"}
  araba -> sunucu : {"name": "car1", "r": [sol, orta, sag], "g": [gx, gy, gz] | null,
                     "yaw": 12.3 | null, "bat": null, "mode": "remote", "t": 123.4}   ~20 Hz

Guvenlik:
  - remote modunda 0.5 sn komut gelmezse araba DURUR (sunucu coktu, Wi-Fi koptu...)
  - orta sensor 7 cm'den yakinsa ileri gitme komutu engellenir (donmeye izin var)

Kullanim (arabada):
  python3 car_client.py --name car1                 # normal calisma
  python3 car_client.py --name car1 --test          # sadece sensorleri ekrana yaz, motor yok
  python3 car_client.py --name car1 --calibrate     # MAX_WHEEL_SPEED olcumu
Laptopta donanimsiz deneme:
  python3 car_client.py --name sim1 --sim --repo ~/physical-ai --port 5101
"""
import argparse
import json
import random
import socket
import sys
import time
from pathlib import Path

PORT = 5005
TELEMETRY_HZ = 20
WATCHDOG_S = 0.5
SAFETY_STOP = 0.07     # m

# Rastgele dolasma (sunucuya baglanamayan araba ya da 'random' modu). Pico firmware'i ile ayni tablo.
RANDOM_COMMANDS = ((0.20, 0.0), (0.12, 1.5), (0.12, -1.5), (0.0, 2.5), (0.0, -2.5))


def _default_repo():
    """--sim icin pai_gym: once bu depo (SelfDriving-car), yoksa ~/physical-ai."""
    root = Path(__file__).resolve().parent.parent.parent
    return root if (root / 'pai_gym').is_dir() else Path.home() / 'physical-ai'


def random_command(ranges, state, now):
    left, center, right = ranges[:3]
    if center < 0.20 or min(left, right) < 0.10:
        return (0.0, 2.5 if left > right else -2.5)
    if now >= state['until']:
        state['cmd'] = random.choice(RANDOM_COMMANDS)
        state['until'] = now + random.uniform(1.0, 3.0)
    return state['cmd']


def safety(v, w, ranges):
    if ranges[1] < SAFETY_STOP and v > 0:
        return 0.0, w
    return v, w


def run(hw, name, port, start_mode='remote', seconds=0, sim=False):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0', port))
    sock.setblocking(False)
    print(f'{name}: UDP {port} portunda sunucu bekleniyor (mod={start_mode}). Durdurmak icin Ctrl+C.')

    mode, server = start_mode, None
    cmd = (0.0, 0.0)
    last_cmd = 0.0
    state = {'cmd': (0.0, 0.0), 'until': 0.0}
    dt = 1.0 / TELEMETRY_HZ
    t0 = next_tick = time.monotonic()
    try:
        while not seconds or time.monotonic() - t0 < seconds:
            # 1) Gelen tum komutlari oku (en yenisi gecerli)
            while True:
                try:
                    data, addr = sock.recvfrom(512)
                except (BlockingIOError, OSError):
                    break
                try:
                    msg = json.loads(data)
                except ValueError:
                    continue
                if server != addr:
                    print(f'{name}: sunucu {addr[0]}:{addr[1]}')
                server = addr
                c = msg.get('cmd')
                if c == 'mode':
                    mode = msg.get('mode', mode)
                elif c == 'drive':
                    cmd = (float(msg['v']), float(msg['w']))
                    last_cmd = time.monotonic()
                elif c == 'stop':
                    cmd = (0.0, 0.0)

            # 2) Sensorleri oku
            ranges = hw.read_ranges()
            gyro, yaw = hw.read_gyro()
            now = time.monotonic()

            # 3) Motorlari sur
            if mode == 'random':
                v, w = random_command(ranges, state, now)
            elif now - last_cmd > WATCHDOG_S:
                v, w = 0.0, 0.0                         # beyin sustu: dur
            else:
                v, w = cmd
            v, w = safety(v, w, ranges)
            hw.drive(v, w)

            # 4) Sunucuya telemetri yolla
            if server:
                tel = {'name': name, 'r': [round(x, 3) for x in ranges],
                       'g': None if gyro is None else [round(x, 2) for x in gyro],
                       'yaw': None if yaw is None else round(yaw, 1),
                       'bat': None, 'mode': mode, 't': round(now - t0, 2)}
                if sim:
                    tel['crashes'] = hw.crashes
                try:
                    sock.sendto(json.dumps(tel).encode(), server)
                except OSError:
                    pass

            # 5) Sabit hizda don (20 Hz)
            hw.tick(dt)
            next_tick += dt
            time.sleep(max(0.0, next_tick - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        hw.drive(0.0, 0.0)
        hw.close()
        sock.close()
        print(f'{name}: durdu.')


def test_sensors(hw):
    """Motor calistirmadan sensorleri 10 Hz ekrana yaz."""
    print('Sensor testi (Ctrl+C ile cik). Elini sensorlerin onune tut, degerler degismeli.')
    try:
        while True:
            r = hw.read_ranges()
            g, yaw = hw.read_gyro()
            gtxt = 'IMU YOK' if g is None else f'gz={g[2]:7.2f} deg/s  yaw={yaw:7.1f} deg'
            print(f'sol={r[0]:5.2f}  orta={r[1]:5.2f}  sag={r[2]:5.2f} m   {gtxt}')
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        hw.close()


def calibrate(hw):
    """MAX_WHEEL_SPEED ve duz gitme olcumu."""
    print('KALIBRASYON. Arabayi yere, onunde en az 1.5 m bos alan olacak sekilde koy.')
    duty = 0.6
    secs = 2.0
    input(f'Enter: araba {secs} sn boyunca %{int(duty * 100)} guc ile ileri gidecek...')
    hw.motors.raw(duty, duty)
    time.sleep(secs)
    hw.motors.stop()
    d = float(input('Gittigi mesafe kac santimetre? ')) / 100.0
    speed = d / secs
    print(f'\nOlculen hiz: {speed:.3f} m/s  (%{int(duty * 100)} guc)')
    from hardware import MIN_DUTY
    # hiz ~ (PWM - MIN_DUTY) modeline gore tam gucteki hiz:
    print(f'hardware.py icine yaz:  MAX_WHEEL_SPEED = {speed * (1 - MIN_DUTY) / (duty - MIN_DUTY):.3f}')
    print('Araba saga kaydiysa LEFT_SCALE degerini, sola kaydiysa RIGHT_SCALE degerini biraz dusur (or. 0.95).')
    hw.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default=socket.gethostname())
    p.add_argument('--port', type=int, default=PORT)
    p.add_argument('--mode', default='remote', choices=['remote', 'random'],
                   help='baslangic modu (sunucu sonra degistirebilir)')
    p.add_argument('--test', action='store_true', help='sadece sensorleri goster')
    p.add_argument('--calibrate', action='store_true', help='hiz kalibrasyonu')
    p.add_argument('--sim', action='store_true', help='donanim yerine simulasyon (laptopta deneme)')
    p.add_argument('--repo', default=str(_default_repo()), help='--sim icin pai_gym iceren depo')
    p.add_argument('--scenario', default=None, help='--sim icin senaryo (ad ya da .json yolu)')
    p.add_argument('--seconds', type=float, default=0)
    a = p.parse_args()

    if a.sim:
        sys.path.insert(0, str(Path(a.repo) / 'pai_gym'))
        from hardware import SimHardware
        hw = SimHardware(scenario=a.scenario)
    else:
        from hardware import CarHardware
        hw = CarHardware()

    if a.test:
        test_sensors(hw)
    elif a.calibrate:
        calibrate(hw)
    else:
        run(hw, a.name, a.port, a.mode, a.seconds, sim=a.sim)


if __name__ == '__main__':
    main()
