"""Iki arabayi AYNI simule arenada, AYNI beyinle egit (PPO, Stable-Baselines3).

    python train_multi.py                      # 1 milyon adim (~30 dk laptopta)
    python train_multi.py --steps 200000       # hizli deneme
    python train_multi.py --noise tof_noise.json --resume   # olculmus sensor gurultusuyle devam et
    python watch_multi.py                      # BASKA bir terminalde: egitimi canli izle

Egitim sirasinda her --export-every adimda model policy_multi.json olarak disari yazilir.
watch_multi.py bu dosyayi izler ve degistikce yeni beyni yukler: robotlarin zamanla
"akillandigini" canli gorursun. Bu JSON, sunucudaki brain_server.py'nin okudugu bicimle AYNI.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default=str(Path.home() / 'physical-ai'), help='physical-ai deposu')
    p.add_argument('--steps', type=int, default=1_000_000)
    p.add_argument('--arenas', type=int, default=4, help='paralel arena sayisi (her birinde 2 araba)')
    p.add_argument('--cars', type=int, default=2)
    p.add_argument('--npcs', type=int, default=None, help='NPC sayisi (varsayilan: senaryodaki)')
    p.add_argument('--radius', type=float, default=0.10, help='araba yaricapi (m)')
    p.add_argument('--out', default=str(HERE / 'models' / 'ppo_multi'))
    p.add_argument('--policy-json', default=str(HERE / 'policy_multi.json'))
    p.add_argument('--export-every', type=int, default=50_000)
    p.add_argument('--resume', action='store_true', help='--out modelinden devam et (kaldigi yerden)')
    p.add_argument('--noise', default=None,
                   help='olculmus sensor gurultusu (tof_noise.json, car/tof_fit.py uretir). Yoksa eski tek gurultu')
    a = p.parse_args()

    sys.path.insert(0, str(Path(a.repo).expanduser() / 'pai_gym'))
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from evaluate import export_policy            # physical-ai'nin kendi disa aktaricisi
    from multi_arena import make_vec_env

    if a.noise:
        print(f'Sensor gurultusu: {a.noise} (her sensor, her bolum ayri)')
    env = make_vec_env(n_arenas=a.arenas, n_cars=a.cars, n_npcs=a.npcs, robot_radius=a.radius, noise=a.noise)
    if a.resume and Path(a.out + '.zip').exists():
        model = PPO.load(a.out, env=env, device='cpu')
        print(f'Devam ediliyor: {a.out}.zip ({model.num_timesteps:,} adimdan)')
    else:
        model = PPO('MlpPolicy', env, verbose=0, n_steps=512, batch_size=256,
                    learning_rate=3e-4, gamma=0.99, ent_coef=0.01, device='cpu')

    class Progress(BaseCallback):
        """Her 10 bin adimda ilerlemeyi yaz; her export-every adimda beyni JSON'a aktar."""

        def __init__(self):
            super().__init__()
            self.lives = deque(maxlen=200)      # son 200 "hayat"in uzunlugu (adim)
            self.ends = deque(maxlen=200)       # bu hayatlar carpismayla mi bitti
            self.last_print = self.last_export = 0
            self.t0 = time.time()
            new = not (a.resume and (HERE / 'train_log.csv').exists())
            self.log = open(HERE / 'train_log.csv', 'w' if new else 'a', encoding='utf-8')
            if new:
                self.log.write('adim,ortalama_hayat_sn,carpma_orani,duvar,engel,npc,araba\n')

        def _on_step(self):
            for info, done in zip(self.locals['infos'], self.locals['dones']):
                if done:
                    self.lives.append(info['steps'])
                    self.ends.append(info['crashed'])
            n = self.num_timesteps
            if n - self.last_print >= 10_000 and self.lives:
                self.last_print = n
                life = sum(self.lives) / len(self.lives) * 0.05
                rate = sum(self.ends) / len(self.ends)
                hits = {k: sum(ar.crash_with[k] for ar in env.arenas) for k in ('duvar', 'engel', 'npc', 'araba')}
                print(f'{n:>9,} adim | ort. hayat {life:5.1f} sn | carparak biten %{rate * 100:5.1f} | '
                      f'toplam carpma: duvar {hits["duvar"]} engel {hits["engel"]} npc {hits["npc"]} '
                      f'araba {hits["araba"]} | {time.time() - self.t0:5.0f} sn', flush=True)
                self.log.write(f'{n},{life:.2f},{rate:.3f},{hits["duvar"]},{hits["engel"]},{hits["npc"]},{hits["araba"]}\n')
                self.log.flush()
            if n - self.last_export >= a.export_every:
                self.last_export = n
                self.export(n)
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                self.model.save(a.out)          # yarida kesilirse --resume ile devam edilebilir
            return True

        def export(self, n):
            tmp = Path(a.policy_json).with_suffix('.tmp')
            export_policy(self.model, {'frames': 3}, 'front3', f'cok-arabali PPO {n // 1000}k',
                          f'ppo-multi-{n // 1000}k', tmp)
            tmp.replace(a.policy_json)          # izleyici yarim dosya okumasin

    cb = Progress()
    print(f'Egitim: {a.steps:,} adim, {a.arenas} arena x {a.cars} araba = {a.arenas * a.cars} oyuncu, tek beyin.')
    print(f'Izlemek icin baska terminalde:  python watch_multi.py --repo {a.repo}\n')
    model.learn(total_timesteps=a.steps, callback=cb, reset_num_timesteps=not a.resume)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    cb.export(model.num_timesteps)
    print(f'\nBitti ({time.time() - cb.t0:.0f} sn). Model: {a.out}.zip  Beyin: {a.policy_json}')
    print('Sunucuya gondermek icin:  scp policy_multi.json pi@10.0.104.45:robot-server/server/policy_latest.json')


if __name__ == '__main__':
    main()
