"""Cok arabali arena: 2 ogrenen araba + NPC'ler + engeller, AYNI dunyada.

Kurallar (oyun gibi):
  - Araba ileri gittikce puan kazanir (gittigi yol kadar).
  - Duvara, engele, NPC'ye ya da DIGER arabaya carparsa: -10 puan ve OYUN BITER.
    O araba arenada bos bir yere yeniden konur ve bastan baslar. Diger araba devam eder.
  - Ona hicbir yon soylenmez. Sadece 3 mesafe sensorunu gorur (sol, orta, sag)
    ve kendi kendine "hayatta kalmak icin engellerden kacmam lazim" sonucuna varmak zorundadir.

Iki araba AYNI beyni (ayni sinir agini) kullanir: her biri ayri bir oyuncu gibi deneyim toplar,
ama ogrenilen sey tek bir modelde birlesir. Buna "parametre paylasimli cok ajanli PPO" denir.

Fizik, sensorler ve NPC davranisi yalcins/physical-ai deposundaki pai_gym/world.py'den gelir;
burada sadece birden fazla arabayi ayni arenaya koyuyoruz.
"""
import json
import math
from pathlib import Path

import numpy as np

from pai_gym.world import (HALF, TOF_SENSORS, TOF_MAX, WHEEL_RADIUS, WHEEL_SEPARATION,
                           Box, Circle, PicoBot, World)
from tof_noise import SensorNoise, load_noise

# Gercek araba ile ayni 5 hareket (pai_robot/policy.py ACTIONS ile ayni sira!)
ACTIONS = (
    ('ileri',       0.20,  0.0),
    ('sol-ileri',   0.12,  1.5),
    ('sag-ileri',   0.12, -1.5),
    ('sola-don',    0.00,  2.5),
    ('saga-don',    0.00, -2.5),
)
OBS_RANGE = 1.5          # m (pai_robot/policy.py ile ayni)
CRASH_PENALTY = -10.0

HERE = Path(__file__).resolve().parent
DEFAULT_SCENARIO = HERE / 'iki_araba.json'


def load_static(path):
    """Senaryo dosyasindan sabit engeller + NPC baslangic yerleri."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    static, npcs = [], []
    for o in data['obstacles']:
        if o['type'] == 'box':
            static.append(('box', o['x'], o['y'], o['w'], o['h']))
        elif o['type'] == 'circle':
            static.append(('circle', o['x'], o['y'], o['r']))
        elif o['type'] == 'pico':
            npcs.append((o['x'], o['y'], o.get('theta', 0.0)))
    return data, static, npcs


class Car:
    """Bir ogrenen araba. Kendi World nesnesi var: o World'un 'robot'u bu araba,
    engelleri ise ortak engeller + NPC'ler + diger arabalarin daireleri."""

    def __init__(self, idx, rng, radius, frames, sensor_noise=True, noise=None):
        self.idx = idx
        # noise verilirse (tof_noise.json) gurultuyu World degil SensorNoise ekler: her sensor ayri
        self.noise = None if noise is None else SensorNoise(noise, rng)
        if self.noise:
            sensor_noise = False
        self.radius = radius
        self.frames = frames
        self.proxy = Circle(0.0, 0.0, radius)        # baskalarinin gordugu daire
        self.world = World(obstacles=[], rng=rng, sensor_noise=sensor_noise,
                           sensors=TOF_SENSORS, robot_radius=radius)
        self.history = []
        self.pending = []
        self.steps = 0
        self.score = 0.0
        self.last_ranges = [TOF_MAX] * 3
        self.last_action = 0
        self.perturb = {}

    @property
    def x(self):
        return self.world.x

    @property
    def y(self):
        return self.world.y

    @property
    def theta(self):
        return self.world.theta

    def read_ranges(self):
        clean = self.world.read_tof()
        return clean if self.noise is None else self.noise.apply(clean)

    def sync_proxy(self):
        self.proxy.x, self.proxy.y = self.world.x, self.world.y

    def obs(self):
        r = np.concatenate(self.history).astype(np.float32)
        return np.clip(r / OBS_RANGE, 0.0, 1.0)

    def remember(self):
        self.history.insert(0, np.array(self.last_ranges))
        del self.history[self.frames:]


class MultiArena:
    """Bir arena: n_cars ogrenen araba + NPC'ler + sabit engeller."""

    def __init__(self, n_cars=2, n_npcs=None, scenario=DEFAULT_SCENARIO, seed=None,
                 robot_radius=0.10, frames=3, dt=0.05, max_steps=1000, randomize=True,
                 sensor_noise=True, noise=None):
        # noise: tof_noise.json'un icerigi (sozluk) ya da dosya yolu. None = eski davranis (tek, ortak gurultu)
        if isinstance(noise, (str, Path)):
            noise = load_noise(noise)
        self.rng = np.random.default_rng(seed)
        self.dt, self.max_steps, self.randomize = dt, max_steps, randomize
        self.meta, static, npc_poses = load_static(scenario)
        self.static = []
        for s in static:
            self.static.append(Box(*s[1:]) if s[0] == 'box' else Circle(*s[1:]))
        if n_npcs is not None:                       # istenirse NPC sayisini degistir
            while len(npc_poses) < n_npcs:
                npc_poses.append((0.0, 0.0, 0.0))
            npc_poses = npc_poses[:n_npcs]
        self.npcs = [PicoBot(x, y, th) for x, y, th in npc_poses]
        self.cars = [Car(i, self.rng, robot_radius, frames, sensor_noise, noise) for i in range(n_cars)]
        for car in self.cars:                        # her arabanin dunyasi: herkes, kendisi haric
            others = [c.proxy for c in self.cars if c is not car]
            car.world.obstacles = self.static + self.npcs + others
        self.crashes = [0] * n_cars                  # istatistik
        self.crash_with = {'duvar': 0, 'engel': 0, 'npc': 0, 'araba': 0}
        self.t = 0.0
        for npc in self.npcs:                        # NPC'leri de bos yerlere koy
            npc.x, npc.y, npc.theta = self._free_pose(npc.r + 0.05, ignore=npc)
        for car in self.cars:
            self.respawn(car)

    # ------------------------------------------------------------
    def _clearance(self, x, y, ignore=None):
        d = min(HALF - abs(x), HALF - abs(y))
        for ob in self.static + self.npcs + [c.proxy for c in self.cars]:
            if ob is ignore:
                continue
            if isinstance(ob, Circle):
                d = min(d, math.hypot(x - ob.x, y - ob.y) - ob.r)
            else:
                dx = max(abs(x - ob.x) - ob.w / 2, 0.0)
                dy = max(abs(y - ob.y) - ob.h / 2, 0.0)
                d = min(d, math.hypot(dx, dy))
        return d

    def _free_pose(self, need, ignore=None):
        for _ in range(500):
            x, y = self.rng.uniform(-HALF + need, HALF - need, size=2)
            if self._clearance(x, y, ignore) > need:
                return x, y, self.rng.uniform(-math.pi, math.pi)
        return 0.0, 0.0, 0.0

    def respawn(self, car):
        """Oyun bitti: arabayi bos bir yere koy, hafizasini ve puanini sifirla."""
        car.proxy.x = car.proxy.y = 99.0             # yer ararken kendine carpmasin
        x, y, th = self._free_pose(car.radius + 0.15, ignore=car.proxy)
        car.world.place_robot(x, y, th)
        car.sync_proxy()
        if self.randomize:                           # gercege benzetme bozukluklari (her bolum farkli)
            r = self.rng
            car.perturb = {'motor_scale': (float(r.uniform(0.85, 1.15)), float(r.uniform(0.85, 1.15))),
                           'latency': int(r.integers(0, 3)),
                           'sensor_bias': float(r.uniform(-0.02, 0.02)),
                           'sensor_dropout': float(r.uniform(0.0, 0.03))}
        else:
            car.perturb = {'motor_scale': (1.0, 1.0), 'latency': 0, 'sensor_bias': 0.0, 'sensor_dropout': 0.0}
        car.world.sensor_bias = car.perturb['sensor_bias']
        car.world.sensor_dropout = car.perturb['sensor_dropout']
        if car.noise:                                # olculmus gurultu: sapma/dropout SensorNoise'da
            car.world.sensor_bias = car.world.sensor_dropout = 0.0
            car.noise.new_episode()
        car.pending = [None] * car.perturb['latency']
        car.steps, car.score = 0, 0.0
        car.last_ranges = car.read_ranges()
        car.history = [np.array(car.last_ranges)] * car.frames

    def _move(self, car, v, w):
        """Diferansiyel surus (world.World.step ile ayni formul, motor farki dahil)."""
        ms = car.perturb['motor_scale']
        if ms != (1.0, 1.0):
            wl = (v - w * WHEEL_SEPARATION / 2) / WHEEL_RADIUS * ms[0]
            wr = (v + w * WHEEL_SEPARATION / 2) / WHEEL_RADIUS * ms[1]
            v = WHEEL_RADIUS * (wl + wr) / 2
            w = WHEEL_RADIUS * (wr - wl) / WHEEL_SEPARATION
        wd = car.world
        wd.v, wd.w = v, w
        wd.theta = (wd.theta + w * self.dt + math.pi) % (2 * math.pi) - math.pi
        wd.x += v * math.cos(wd.theta) * self.dt
        wd.y += v * math.sin(wd.theta) * self.dt
        car.sync_proxy()

    def _what_hit(self, car):
        x, y, R = car.x, car.y, car.radius
        if min(HALF - abs(x), HALF - abs(y)) - R <= 0:
            return 'duvar'
        for c in self.cars:
            if c is not car and math.hypot(x - c.x, y - c.y) - c.radius - R <= 0:
                return 'araba'
        for n in self.npcs:
            if math.hypot(x - n.x, y - n.y) - n.r - R <= 0:
                return 'npc'
        return 'engel'

    # ------------------------------------------------------------
    def step(self, actions):
        """actions: her araba icin bir eylem indeksi. Dondurur: obs, reward, terminated, truncated, info (liste)."""
        speeds = []
        for car, a in zip(self.cars, actions):
            car.last_action = int(a)
            car.pending.append(int(a))
            applied = car.pending.pop(0)
            _, v, w = ACTIONS[applied] if applied is not None else ('bekle', 0.0, 0.0)
            self._move(car, v, w)
            speeds.append(v)
        for npc in self.npcs:                       # NPC'ler: rastgele ama carpmadan dolasir
            npc.step(self.cars[0].world, self.dt)    # (cars[0] dunyasi: diger arabalari da gorur)
        self.t += self.dt

        out = []
        for car, v in zip(self.cars, speeds):
            car.steps += 1
            car.last_ranges = car.read_ranges()
            car.remember()
            crashed = car.world.collided()
            reward = v                              # ilerledikce puan (yon soylenmez)
            what = None
            if crashed:
                reward += CRASH_PENALTY
                what = self._what_hit(car)
            car.score += reward
            out.append((car.obs(), reward, crashed, car.steps >= self.max_steps,
                        {'crashed': crashed, 'hit': what, 'score': car.score, 'steps': car.steps}))
        # Oyun bitenleri yeniden baslat (hepsi hesaplandiktan sonra: iki araba birbirine carptiysa ikisi de bilir)
        result = []
        for car, (obs, rew, term, trunc, info) in zip(self.cars, out):
            if term or trunc:
                info['terminal_observation'] = obs
                if term:
                    self.crashes[car.idx] += 1
                    self.crash_with[info['hit']] += 1
                self.respawn(car)
                obs = car.obs()
            result.append((obs, rew, term, trunc, info))
        return result

    def observations(self):
        return [car.obs() for car in self.cars]


# ---------------- Stable-Baselines3 icin VecEnv ----------------
def make_vec_env(n_arenas=4, n_cars=2, seed=0, **kw):
    """Her arena n_cars oyuncu verir; toplam n_arenas * n_cars paralel oyuncu, TEK model."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    class MultiCarVecEnv(VecEnv):
        def __init__(self):
            self.arenas = [MultiArena(n_cars=n_cars, seed=seed + i, **kw) for i in range(n_arenas)]
            frames = self.arenas[0].cars[0].frames
            obs_space = gym.spaces.Box(0.0, 1.0, shape=(3 * frames,), dtype=np.float32)
            super().__init__(n_arenas * n_cars, obs_space, gym.spaces.Discrete(len(ACTIONS)))
            self._actions = None

        def reset(self):
            return np.stack([o for a in self.arenas for o in a.observations()])

        def step_async(self, actions):
            self._actions = actions

        def step_wait(self):
            obs, rews, dones, infos = [], [], [], []
            for i, arena in enumerate(self.arenas):
                acts = self._actions[i * n_cars:(i + 1) * n_cars]
                for o, r, term, trunc, info in arena.step(acts):
                    if trunc and not term:
                        info['TimeLimit.truncated'] = True
                    obs.append(o)
                    rews.append(r)
                    dones.append(term or trunc)
                    infos.append(info)
            return np.stack(obs), np.array(rews, dtype=np.float32), np.array(dones), infos

        def close(self):
            pass

        def get_attr(self, attr_name, indices=None):
            return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

        def set_attr(self, attr_name, value, indices=None):
            pass

        def env_method(self, method_name, *args, indices=None, **kwargs):
            return [None] * len(self._get_indices(indices))

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * len(self._get_indices(indices))

        def seed(self, seed=None):
            return [None] * self.num_envs

    return MultiCarVecEnv()
