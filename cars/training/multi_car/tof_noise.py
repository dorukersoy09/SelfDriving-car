"""Gercek sensorlere benzeyen ToF gurultusu (her sensor icin AYRI), egitimde kullanilir.

tof_noise.json'u car/tof_fit.py uretir (gercek olcumlerden). Her bolumun basinda HER sensor icin
araliklardan rastgele bir "kisilik" secilir:
    std      = taban + oran * mesafe       (uzaktaki engel daha titrek olculur)
    sapma    = -bias_m .. +bias_m          (duzeltmeden sonra kalan hata)
    dropout  = olcemedigi anlar (TOF_MAX okunur, arabadaki gibi)
    spike    = sacma tek okumalar (rastgele bir mesafe)
Sonra arabadaki gibi: TOF_LIMIT'ten uzak = TOF_MAX, son `filter` okumanin medyani.
Boylece model sim'de, gercekte gorecegi sinyalin AYNISINI (hatta biraz kotusunu) gorur.
"""
import json
from pathlib import Path

import numpy as np

from pai_gym.world import TOF_MAX, TOF_MIN


def load_noise(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    for key in ('noise_base_m', 'noise_rel', 'bias_m', 'dropout', 'spike'):
        if key not in cfg:
            raise ValueError(f'{path}: "{key}" eksik (tof_fit.py --noise-out ile uret)')
    return cfg


class SensorNoise:
    """Bir arabanin 3 sensorunun gurultusu. new_episode() ile her bolum yeni kisilik."""

    def __init__(self, cfg, rng, n=3):
        self.cfg, self.rng, self.n = cfg, rng, n
        self.window = max(1, int(cfg.get('filter', 1)))
        self.limit = float(cfg.get('limit_m', TOF_MAX))
        self.new_episode()

    def new_episode(self):
        c, r, n = self.cfg, self.rng, self.n
        self.base = r.uniform(*c['noise_base_m'], size=n)
        self.rel = r.uniform(*c['noise_rel'], size=n)
        self.bias = r.uniform(-c['bias_m'], c['bias_m'], size=n)
        self.dropout = r.uniform(*c['dropout'], size=n)
        self.spike = r.uniform(*c['spike'], size=n)
        self.recent = []                       # medyan filtresi icin son okumalar

    def apply(self, clean):
        """Temiz mesafeler (m) -> gercekci okumalar (m)."""
        d = np.asarray(clean, dtype=float)
        r = self.rng
        d = d + self.bias + r.normal(0.0, 1.0, size=self.n) * (self.base + self.rel * d)
        spike = r.random(self.n) < self.spike
        d = np.where(spike, r.uniform(TOF_MIN, self.limit, size=self.n), d)
        drop = r.random(self.n) < self.dropout
        d = np.where(drop | (d > self.limit) | (d <= 0), TOF_MAX, d)
        d = np.clip(d, TOF_MIN, TOF_MAX)
        self.recent.append(d)
        del self.recent[:-self.window]
        # arabadaki RangeFilter ile ayni: sirala, ortadakini al
        return [float(x) for x in np.sort(self.recent, axis=0)[len(self.recent) // 2]]
