"""Merkezi beyin sunucusu: tum arabalari ve NPC'leri tek yerden yonetir.

  - "learner" arabalar: TEK ortak ogrenmis model (PPO politikasi) ile surulur.
    Iki araba ayni beyni paylasir; her arabanin sadece kendi kisa hafizasi (son 3 olcum) vardir.
  - "npc" robotlar: sunucu rastgele dolastirir, onlerinde engel varsa doner (carpmadan dolasma).
  - Tum telemetri logs/ klasorune JSONL olarak yazilir (sonra analiz / kalibrasyon / yeni egitim icin).

Mimari yalcins/physical-ai ile ayni: beyin bilgisayarda, robotlar "govde", UDP + JSON, port 5005,
politika docs/data/policy_latest.json bicimindedir ve numpy ile calisir (sunucuda torch GEREKMEZ).

Kullanim (sunucu Pi'de):
    python3 brain_server.py                         # fleet.json + policy_latest.json
    python3 brain_server.py --mode rule             # model yokken elle yazilmis kurallarla
    python3 brain_server.py --only car1             # sadece bir araba
Yeni bir model kopyalandiginda (policy_latest.json degisince) sunucu onu kendiliginden yeniden yukler.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STALE_S = 0.5          # bu kadar suredir telemetri gelmiyorsa robot "cevrimdisi"


def default_repo():
    """pai_robot paketini bul: once bu deponun koku (SelfDriving-car), sonra ~/robot-server, sonra ~/physical-ai."""
    for c in (HERE.parent.parent, HERE.parent, Path.home() / 'physical-ai'):
        if (c / 'pai_robot').is_dir():
            return str(c)
    return str(Path.home() / 'physical-ai')


def import_pai_robot(repo):
    sys.path.insert(0, str(Path(repo).expanduser()))
    try:
        from pai_robot.policy import ACTIONS, Policy
        from pai_robot.udp import UdpRobot
    except ImportError as e:
        raise SystemExit(f'pai_robot bulunamadi ({repo}): {e}\n'
                         f'  Mac\'ten deploy.sh calistir (pai_robot\'u da kopyalar) ya da --repo ile yolu ver.')
    return ACTIONS, Policy, UdpRobot


# ---------------- NPC: rastgele ama carpmadan dolasma ----------------
class Wanderer:
    """physical-ai'deki PicoBot / Pico firmware'i ile ayni kural:
    onde engel varsa bos tarafa don; yoksa 1-3 sn'de bir rastgele hareket sec."""
    COMMANDS = ((0.20, 0.0), (0.12, 1.5), (0.12, -1.5), (0.0, 2.5), (0.0, -2.5))
    CENTER_STOP, SIDE_STOP, TURN_W = 0.20, 0.10, 2.5

    def __init__(self, speed=1.0):
        self.speed = speed
        self.cmd, self.until = (0.0, 0.0), 0.0

    def command(self, ranges, now):
        left, center, right = ranges[:3]
        if center < self.CENTER_STOP or min(left, right) < self.SIDE_STOP:
            return 0.0, self.TURN_W if left > right else -self.TURN_W
        if now >= self.until:
            self.cmd = random.choice(self.COMMANDS)
            self.until = now + random.uniform(1.0, 3.0)
        return self.cmd[0] * self.speed, self.cmd[1]


# ---------------- Model yokken: elle yazilmis kural ----------------
def rule_command(ranges):
    left, center, right = ranges[:3]
    if center < 0.25:
        return (0.0, 2.5) if left > right else (0.0, -2.5)
    if left < 0.20:
        return 0.12, -1.5
    if right < 0.20:
        return 0.12, 1.5
    return 0.20, 0.0


class Brain:
    """Paylasilan model. Dosya degisirse yeniden yukler."""

    def __init__(self, Policy, path, mode):
        self.Policy, self.path, self.mode = Policy, Path(path), mode
        self.mtime = None
        self.data = None
        self.name = 'kural' if mode == 'rule' else '-'
        self.reload()

    def reload(self):
        if self.mode == 'rule' or not self.path.exists():
            return False
        m = self.path.stat().st_mtime
        if m == self.mtime:
            return False
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            self.Policy(data)                     # bozuk dosyayi erken yakala
        except (ValueError, KeyError) as e:
            print(f'UYARI: {self.path} okunamadi ({e}), eski model ile devam.')
            return False
        self.data, self.mtime = data, m
        self.name = data.get('name', data.get('id', self.path.name))
        print(f'MODEL yuklendi: {self.name} (hafiza {data["frames"]} kare, sensor {data["sensor_layout"]})')
        return True

    def new_driver(self):
        """Her araba icin ayri hafizali surucu (ama agirliklar ortak)."""
        return None if self.data is None else self.Policy(self.data)


def make_robot_class(UdpRobot):
    class Robot(UdpRobot):
        """UdpRobot + son paket zamani (cevrimdisi tespiti icin)."""
        last_rx = 0.0

        def _drain(self):
            before = self.last
            while True:
                try:
                    data, _ = self.sock.recvfrom(1024)
                except (BlockingIOError, ConnectionRefusedError, OSError):
                    break
                try:
                    self.last = json.loads(data)
                    self.last_rx = time.monotonic()
                except ValueError:
                    pass
            return self.last is not before

        @property
        def online(self):
            return time.monotonic() - self.last_rx < STALE_S
    return Robot


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fleet', default=str(HERE / 'fleet.json'))
    p.add_argument('--policy', default=str(HERE / 'policy_latest.json'))
    p.add_argument('--repo', default=default_repo(), help='pai_robot klasorunu iceren depo (otomatik bulunur)')
    p.add_argument('--mode', choices=['model', 'rule'], default='model')
    p.add_argument('--hz', type=float, default=20.0, help='kontrol dongusu (simulasyon 20 Hz ile egitildi)')
    p.add_argument('--only', nargs='*', help='sadece bu adlardaki robotlar')
    p.add_argument('--seconds', type=float, default=0)
    p.add_argument('--quiet', action='store_true')
    a = p.parse_args()

    ACTIONS, Policy, UdpRobot = import_pai_robot(a.repo)
    Robot = make_robot_class(UdpRobot)
    fleet = json.loads(Path(a.fleet).read_text(encoding='utf-8'))['robots']
    if a.only:
        fleet = [r for r in fleet if r['name'] in a.only]

    brain = Brain(Policy, a.policy, a.mode)
    if a.mode == 'model' and brain.data is None:
        print(f'UYARI: {a.policy} yok. Model gelene kadar ogrenen arabalar KURAL ile surulecek.')

    robots = []
    for r in fleet:
        rb = Robot(r['host'], port=r.get('port', 5005), mode='remote')
        robots.append({'cfg': r, 'robot': rb, 'role': r.get('role', 'learner'),
                       'driver': brain.new_driver(), 'npc': Wanderer(r.get('speed', 1.0)),
                       'cmd': (0.0, 0.0), 'act': '-'})
        print(f"{r['name']:8} {r.get('role', 'learner'):7} {r['host']}:{r.get('port', 5005)}")

    log_dir = HERE / 'logs'
    log_dir.mkdir(exist_ok=True)
    log = open(log_dir / time.strftime('%Y%m%d-%H%M%S.jsonl'), 'w', encoding='utf-8')
    print(f'Kayit: {log.name}\nCtrl+C ile tum robotlar durur.\n')

    dt = 1.0 / a.hz
    t0 = next_tick = time.monotonic()
    last_print = last_reload = 0.0
    try:
        while not a.seconds or time.monotonic() - t0 < a.seconds:
            now = time.monotonic()
            if now - last_reload > 2.0:                       # yeni model geldi mi?
                last_reload = now
                if brain.reload():
                    for x in robots:
                        x['driver'] = brain.new_driver()

            for x in robots:
                rb = x['robot']
                fresh = rb._drain()
                tel = rb.last
                if not rb.online:
                    rb.drive(0.0, 0.0)                        # robot bizi tanisin ve dursun
                    if x['driver']:
                        x['driver'].reset()                   # geri geldiginde temiz hafiza
                    x['cmd'], x['act'] = (0.0, 0.0), 'CEVRIMDISI'
                    continue
                if tel.get('mode') != 'remote':
                    rb.set_mode('remote')
                ranges = tel['r']
                if x['role'] == 'npc':
                    v, w = x['npc'].command(ranges, now)
                    act = 'npc'
                elif x['driver'] is not None:
                    i = x['driver'].act(ranges)
                    act, v, w = ACTIONS[i]
                else:
                    v, w = rule_command(ranges)
                    act = 'kural'
                rb.drive(v, w)
                x['cmd'], x['act'] = (v, w), act
                if fresh:
                    log.write(json.dumps({'t': round(now - t0, 3), 'name': x['cfg']['name'], 'role': x['role'],
                                          'r': ranges, 'g': tel.get('g'), 'yaw': tel.get('yaw'),
                                          'act': act, 'v': v, 'w': w}) + '\n')

            if not a.quiet and now - last_print > 1.0:
                last_print = now
                lines = [f'--- {now - t0:6.1f} sn  model: {brain.name}']
                for x in robots:
                    tel = x['robot'].last or {}
                    r = tel.get('r')
                    rtxt = ' '.join(f'{v:4.2f}' for v in r) if r else '  -    -    - '
                    g = tel.get('g')
                    gtxt = f'gz={g[2]:6.1f}' if g else 'gyro=yok'
                    extra = f" carpma={tel['crashes']}" if 'crashes' in tel else ''
                    lines.append(f"{x['cfg']['name']:8} {x['role']:7} mesafe(m)={rtxt}  {gtxt}  "
                                 f"-> {x['act']:10} v={x['cmd'][0]:.2f} w={x['cmd'][1]:+.1f}{extra}")
                print('\n'.join(lines), flush=True)

            next_tick += dt
            time.sleep(max(0.0, next_tick - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        for x in robots:
            for _ in range(3):
                x['robot'].stop()
            x['robot'].sock.close()
        log.close()
        print('\nTum robotlara DUR gonderildi.')


if __name__ == '__main__':
    main()
