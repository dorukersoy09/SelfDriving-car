"""Egitimi CANLI izle: iki araba, NPC ve engeller ustten gorunur.

    python watch_multi.py                         # policy_multi.json'u izler, degisince yeni beyni yukler
    python watch_multi.py --mode random           # hic bilmeyen robotlar (karsilastirma icin)
    python watch_multi.py --record video.mp4 --seconds 30     # pencere acmadan video kaydet

Sadece numpy + pygame gerekir (torch gerekmez). Ekranda:
  turuncu ve mor daireler = iki ogrenen araba (burun cizgisi bakis yonu), yesil koniler = ToF sensorleri
  kirmizi = NPC, mavi = sabit engel. Altta: her arabanin puani, hayat suresi ve carpma sayisi.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZE, PANEL = 640, 120
CAR_COLORS = [(230, 140, 40), (150, 80, 200), (40, 160, 160), (200, 60, 120)]


def forward(layers, x):
    for W, b, act in layers:
        x = W @ x + b
        if act == 'tanh':
            x = np.tanh(x)
        elif act == 'relu':
            x = np.maximum(x, 0.0)
    return int(np.argmax(x))


def load_layers(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    return [(np.array(L['W']), np.array(L['b']), L['act']) for L in d['layers']], d.get('name', path.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default=str(Path.home() / 'physical-ai'))
    p.add_argument('--policy', default=str(HERE / 'policy_multi.json'))
    p.add_argument('--mode', choices=['model', 'random'], default='model')
    p.add_argument('--npcs', type=int, default=None)
    p.add_argument('--radius', type=float, default=0.10)
    p.add_argument('--record', help='pencere acmadan .mp4 kaydet')
    p.add_argument('--seconds', type=float, default=30)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--noise', default=None, help='olculmus sensor gurultusu (tof_noise.json)')
    a = p.parse_args()

    if a.record:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
    sys.path.insert(0, str(Path(a.repo).expanduser() / 'pai_gym'))
    import pygame
    from pai_gym.world import HALF, TOF_FOV, Box, Circle
    from multi_arena import ACTIONS, MultiArena

    scale = SIZE / (2 * HALF)

    def px(x, y):
        return int((x + HALF) * scale), int((HALF - y) * scale)

    arena = MultiArena(n_npcs=a.npcs, robot_radius=a.radius, seed=a.seed, randomize=False, noise=a.noise)
    pygame.init()
    screen = (pygame.Surface((SIZE, SIZE + PANEL)) if a.record
              else pygame.display.set_mode((SIZE, SIZE + PANEL)))
    if not a.record:
        pygame.display.set_caption('Iki araba, tek beyin - canli egitim izleme')
    font = pygame.font.SysFont('dejavusans', 15)
    clock = pygame.time.Clock()

    layers, name, mtime = None, 'rastgele', None
    policy_path = Path(a.policy)
    best = [0.0] * len(arena.cars)
    frames, writer = 0, None
    if a.record:
        import imageio
        writer = imageio.get_writer(a.record, fps=20, codec='libx264', quality=7, macro_block_size=8)

    running = True
    while running:
        if a.mode == 'model' and policy_path.exists() and policy_path.stat().st_mtime != mtime:
            try:
                layers, name = load_layers(policy_path)
                mtime = policy_path.stat().st_mtime
            except (ValueError, KeyError):
                pass                                  # dosya yaziliyor olabilir; sonra tekrar dene
        if not a.record:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False

        acts = []
        for car in arena.cars:
            if a.mode == 'model' and layers is not None:
                acts.append(forward(layers, car.obs()))
            else:
                acts.append(int(arena.rng.integers(len(ACTIONS))))
        alive = [car.steps for car in arena.cars]
        for i, (_, _, term, trunc, info) in enumerate(arena.step(acts)):
            if term or trunc:
                best[i] = max(best[i], alive[i] * arena.dt)

        # --- ciz ---
        s = screen
        s.fill((235, 230, 218))
        pygame.draw.rect(s, (150, 110, 70), (0, 0, SIZE, SIZE), 6)
        for ob in arena.static:
            if isinstance(ob, Circle):
                pygame.draw.circle(s, (60, 120, 200), px(ob.x, ob.y), int(ob.r * scale))
            elif isinstance(ob, Box):
                x0, y0 = px(ob.x - ob.w / 2, ob.y + ob.h / 2)
                pygame.draw.rect(s, (60, 120, 200), (x0, y0, int(ob.w * scale), int(ob.h * scale)))
        for n in arena.npcs:
            pygame.draw.circle(s, (210, 70, 60), px(n.x, n.y), int(n.r * scale))
            pygame.draw.line(s, (40, 40, 40), px(n.x, n.y),
                             px(n.x + n.r * math.cos(n.theta), n.y + n.r * math.sin(n.theta)), 2)
        cone = pygame.Surface(s.get_size(), pygame.SRCALPHA)
        for car in arena.cars:
            for (_, fwd, side, ang), d in zip(car.world.sensors, car.last_ranges):
                ox, oy, hd = car.world.sensor_origin(fwd, side, ang)
                col = (220, 50, 50) if d < 0.15 else (40, 160, 90)
                pts = [px(ox, oy)] + [px(ox + d * math.cos(hd + o), oy + d * math.sin(hd + o))
                                      for o in np.linspace(-TOF_FOV / 2, TOF_FOV / 2, 7)]
                pygame.draw.polygon(cone, (*col, 50), pts)
        s.blit(cone, (0, 0))
        for i, car in enumerate(arena.cars):
            col = CAR_COLORS[i % len(CAR_COLORS)]
            pygame.draw.circle(s, col, px(car.x, car.y), int(car.radius * scale))
            pygame.draw.line(s, (30, 30, 30), px(car.x, car.y),
                             px(car.x + car.radius * math.cos(car.theta), car.y + car.radius * math.sin(car.theta)), 3)
            s.blit(font.render(str(i + 1), True, (255, 255, 255)), px(car.x - 0.02, car.y + 0.03))

        pygame.draw.rect(s, (250, 248, 243), (0, SIZE, SIZE, PANEL))
        hits = arena.crash_with
        lines = [f'Beyin: {name if a.mode == "model" else "rastgele (hic bilmiyor)"}   zaman {arena.t:6.1f} sn']
        for i, car in enumerate(arena.cars):
            lines.append(f'Araba {i + 1}: hayat {car.steps * arena.dt:5.1f} sn  en iyi {best[i]:5.1f} sn  '
                         f'carpma {arena.crashes[i]:3d}  eylem {ACTIONS[car.last_action][0]}')
        lines.append(f'Carpmalar: duvar {hits["duvar"]}  engel {hits["engel"]}  npc {hits["npc"]}  '
                     f'araba-araba {hits["araba"]}')
        for k, t in enumerate(lines):
            s.blit(font.render(t, True, (40, 40, 40)), (12, SIZE + 8 + k * 22))

        if a.record:
            writer.append_data(np.transpose(pygame.surfarray.array3d(s), (1, 0, 2)))
            frames += 1
            if frames >= a.seconds * 20:
                running = False
        else:
            pygame.display.flip()
            clock.tick(20)
    if writer:
        writer.close()
        print(f'Video: {a.record}  carpmalar: {arena.crashes}  {dict(arena.crash_with)}')
    pygame.quit()


if __name__ == '__main__':
    main()
