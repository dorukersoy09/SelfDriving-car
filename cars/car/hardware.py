"""Arabanin donanimi: motorlar (L298N), 3x VL53L0X ToF, MPU-6050 jiroskop.

Bu dosya yalnizca "govde" ile konusur. Karar vermez; kararlari sunucudaki beyin verir.
Pin plani (engel_kac.py ile ayni, 2 Kasim'a kadar calisiyordu):

  Motor (gpiozero Motor):  sol  = forward 19, backward 13, enable 18
                           sag  = forward  5, backward  6, enable 12
  ToF XSHUT:               sol GPIO 4 (0x30), orta GPIO 17 (0x31), sag GPIO 27 (0x32)
  I2C:                     SDA GPIO 2 (pin 3), SCL GPIO 3 (pin 5)
  MPU-6050:                ayni I2C hatti, adres 0x68

Kurulum (arabada):
  sudo apt install -y python3-gpiozero python3-smbus2 i2c-tools
  pip install adafruit-circuitpython-vl53l0x   (venv icinde, bkz. README)
"""
import json
import math
import time
from pathlib import Path

# ------------------------------------------------------------------
# KALIBRASYON: bunlari kendi arabana gore OLC ve degistir (README, "Kalibrasyon").
# Simulasyon (pai_gym) robotun m/s cinsinden hizlarla gittigini varsayar; bu sayilar
# "0.20 m/s ileri" komutunu dogru PWM degerine cevirir. Yanlis olursa ogrenen beyin
# gercekte simulasyondakinden cok hizli/yavas bir araba surer.
# ------------------------------------------------------------------
WHEEL_SEPARATION = 0.13   # m: iki tekerin ortalari arasi mesafe (cetvelle olc)
MAX_WHEEL_SPEED = 0.45    # m/s: motor tam guc (value=1.0) iken tekerin hizi (car_client.py --calibrate)
MIN_DUTY = 0.30           # bu PWM'in altinda L298N motorlari donduremez (olu bolge)
LEFT_SCALE = 1.0          # araba duz gitmiyorsa: hizli tarafin carpanini biraz dusur (or. 0.95)
RIGHT_SCALE = 1.0

# Pinler (BCM numaralari)
LEFT_MOTOR = dict(forward=19, backward=13, enable=18)
RIGHT_MOTOR = dict(forward=5, backward=6, enable=12)
XSHUT_PINS = (4, 17, 27)              # sol, orta, sag
TOF_ADDRESSES = (0x30, 0x31, 0x32)    # sol, orta, sag
MPU_ADDRESS = 0x68

TOF_MAX = 4.0     # m: "hicbir sey gorunmuyor" degeri (simulasyonla ayni)
TOF_LIMIT = 2.0   # m: VL53L0X bundan uzagi guvenilir olcemez -> TOF_MAX say

# ------------------------------------------------------------------
# SENSOR DUZELTME + YUMUSATMA
# Her ToF sensoru biraz farkli olcer (biri hep 2 cm fazla der, digeri daha "titrek"tir).
#  1) Duzeltme: tof_measure.py ile duvara bilinen mesafelerden olc, tof_fit.py bu dosyayi uretir:
#       tof_calibration.json  ->  dogru_mesafe = scale * okunan + offset   (her sensor icin ayri)
#     Dosya yoksa duzeltme yapilmaz (scale 1, offset 0).
#  2) Yumusatma: son TOF_FILTER olcumun ORTANCASI (medyan). Tek bir sacma okumayi (ani 4 m ya da
#     ani 0 cm) yok eder. 3 iyi bir deger: 20 Hz'de en fazla ~1 adim gecikme ekler.
#     Simulasyon da bu gecikmeyi "latency" bozuklugu olarak zaten ogretiyor.
# ------------------------------------------------------------------
TOF_CALIBRATION_FILE = Path(__file__).resolve().parent / 'tof_calibration.json'
TOF_FILTER = 3    # medyan penceresi (1 = filtre yok)


def load_tof_calibration(path=TOF_CALIBRATION_FILE):
    """[(scale, offset)] x 3 (sol, orta, sag). Dosya yoksa duzeltmesiz (1, 0)."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        cal = [(float(s['scale']), float(s['offset'])) for s in data['sensors'][:3]]
        print(f'ToF kalibrasyonu yuklendi: {path}')
        return cal
    except FileNotFoundError:
        return [(1.0, 0.0)] * 3
    except (ValueError, KeyError, TypeError) as e:
        print(f'UYARI: {path} okunamadi ({e}). ToF duzeltmesi kapali.')
        return [(1.0, 0.0)] * 3


class RangeFilter:
    """Bir sensorun son `window` olcumunun medyani. Donanimsiz da test edilebilir."""

    def __init__(self, window=TOF_FILTER):
        self.window = max(1, int(window))
        self.values = []

    def update(self, x):
        self.values.append(x)
        del self.values[:-self.window]                  # sadece son `window` tanesini tut
        return sorted(self.values)[len(self.values) // 2]


def correct_range(raw_m, scale=1.0, offset=0.0):
    """Ham okuma (m, gecersizse None) -> duzeltilmis mesafe (m). Gecersiz/uzak = TOF_MAX."""
    if raw_m is None:
        return TOF_MAX
    m = scale * raw_m + offset
    if m <= 0 or m > TOF_LIMIT:
        return TOF_MAX
    return m


def wheel_duties(v, w):
    """(v m/s, w rad/s) -> (sol, sag) motor degerleri, -1..1 arasi.

    Diferansiyel surus: sola donmek icin (w > 0) sag teker sol tekerden hizli doner.
    pai_gym/world.py'deki wheel_speeds ile ayni formul.
    """
    left = (v - w * WHEEL_SEPARATION / 2) / MAX_WHEEL_SPEED * LEFT_SCALE
    right = (v + w * WHEEL_SEPARATION / 2) / MAX_WHEEL_SPEED * RIGHT_SCALE
    return _deadband(left), _deadband(right)


def _deadband(d):
    """Istenen hiz orani (0..1) -> PWM. Motor MIN_DUTY'nin altinda donmez; bu yuzden
    hizi MIN_DUTY..1 araligina yayariz: hiz ~ (PWM - MIN_DUTY) kabul edilir."""
    if abs(d) < 0.02:
        return 0.0
    d = max(-1.0, min(1.0, d))
    return math.copysign(MIN_DUTY + (1.0 - MIN_DUTY) * abs(d), d)


class Motors:
    def __init__(self):
        from gpiozero import Motor
        self.left = Motor(**LEFT_MOTOR, pwm=True)
        self.right = Motor(**RIGHT_MOTOR, pwm=True)

    def drive(self, v, w):
        self.left.value, self.right.value = wheel_duties(v, w)

    def raw(self, left, right):
        """Kalibrasyon icin dogrudan PWM (-1..1)."""
        self.left.value, self.right.value = left, right

    def stop(self):
        self.left.stop()
        self.right.stop()

    def close(self):
        self.stop()
        self.left.close()
        self.right.close()


def _is_vl53l1x(bus=1, addr=0x29):
    """0x29'daki sensor VL53L1X mi? (model id 0x010F = 0xEA). VL53L0X'te 0xC0 = 0xEE."""
    try:
        from smbus2 import SMBus, i2c_msg
        with SMBus(bus) as b:
            if b.read_byte_data(addr, 0xC0) == 0xEE:        # once salt-okuma ile VL53L0X'i ele
                return False
            w, r = i2c_msg.write(addr, [0x01, 0x0F]), i2c_msg.read(addr, 1)
            b.i2c_rdwr(w, r)
            return list(r)[0] == 0xEA
    except OSError:
        return False


class ToFArray:
    """3x VL53L0X. Hepsi acilista 0x29'dadir; XSHUT ile tek tek acip adres veririz."""

    def __init__(self):
        import board
        import busio
        import adafruit_vl53l0x
        from gpiozero import DigitalOutputDevice
        self.i2c = busio.I2C(board.SCL, board.SDA)
        # Pin nesnelerini SAKLA: silinirlerse pin serbest kalir ve sensor kapanir.
        self.xshut = [DigitalOutputDevice(p, initial_value=False) for p in XSHUT_PINS]
        time.sleep(0.2)                                     # engel_kac.py ile ayni: hepsi kapali, otur
        self.sensors = []                                   # [sol, orta, sag]; baslamayan = None
        for name, pin, addr in zip(("sol", "orta", "sag"), self.xshut, TOF_ADDRESSES):
            pin.on()
            time.sleep(0.05)
            s = None
            for attempt in range(3):                        # engel_kac.py gibi 3 deneme
                try:
                    if _is_vl53l1x():                       # yesil araba (car1) VL53L1X kullaniyor
                        import adafruit_vl53l1x
                        s = adafruit_vl53l1x.VL53L1X(self.i2c)
                        s.set_address(addr)
                        s.distance_mode = 2                 # long: 4 m'ye kadar
                        s.timing_budget = 50
                        s.start_ranging()
                        s.is_l1x = True
                    else:
                        s = adafruit_vl53l0x.VL53L0X(self.i2c)  # yeni acilan sensor 0x29'da
                        s.set_address(addr)
                        s.is_l1x = False
                    print(f"ToF {name}: {'VL53L1X' if s.is_l1x else 'VL53L0X'} -> {hex(addr)}")
                    break
                except (OSError, RuntimeError, ValueError) as e:
                    print(f"ToF {name}: deneme {attempt + 1} basarisiz -> {e}")
                    s = None
                    time.sleep(0.2)
            if s is None:
                pin.off()                                   # 0x29'u bir sonrakine birak
                print(f"ToF {name}: BASLAMADI, TOF_MAX okunacak")
            elif not s.is_l1x and hasattr(s, 'start_continuous'):            # surekli olcum: okuma beklemez, daha hizli
                s.start_continuous()
            self.sensors.append(s)
        self.raw = [None] * 3                               # ham son okuma (m), gecersizse None
        self.calibration = load_tof_calibration()
        self.filters = [RangeFilter() for _ in range(3)]

    def read_raw(self):
        """[sol, orta, sag] HAM metre (duzeltme ve filtre YOK). Gecersiz okuma = None.
        tof_measure.py bunu kullanir. Yeni olcum yoksa ya da I2C hatasi varsa son deger kalir."""
        for i, s in enumerate(self.sensors):
            if s is None:
                continue
            try:
                if s.is_l1x:
                    if not s.data_ready:
                        continue                             # yeni olcum yok: son degeri koru
                    cm = s.distance
                    s.clear_interrupt()
                    mm = -1 if cm is None else cm * 10.0
                else:
                    mm = s.range
                self.raw[i] = mm / 1000.0 if mm > 0 else None
            except OSError:
                pass                                         # I2C hatasi: son degeri koru
        return list(self.raw)

    def read(self):
        """[sol, orta, sag] metre: duzeltilmis + medyan filtreli. Gecersiz/uzak = TOF_MAX (simulasyondaki gibi)."""
        out = []
        for raw, (scale, offset), f in zip(self.read_raw(), self.calibration, self.filters):
            out.append(f.update(correct_range(raw, scale, offset)))
        return out

    def close(self):
        for s in self.sensors:
            if s is None:
                continue
            try:
                if s.is_l1x:
                    s.stop_ranging()
                elif hasattr(s, 'stop_continuous'):
                    s.stop_continuous()
            except OSError:
                pass
        for p in self.xshut:
            p.off()


class MPU6050:
    """Sadece jiroskop (deg/s) + yaw acisi. smbus2 ile dogrudan register okur.

    COK ONEMLI: MPU-6050 acilista UYKU modundadir ve uyandirilmazsa HEP 0 okur.
    Uyandirmak icin PWR_MGMT_1 (0x6B) register'ina 0 yazilir. Asagida bunu yapiyoruz.
    Sorun surerse once `python3 imu_test.py` calistir.
    """
    PWR_MGMT_1, GYRO_CONFIG, GYRO_XOUT_H, WHO_AM_I = 0x6B, 0x1B, 0x43, 0x75
    LSB_PER_DPS = 131.0   # +-250 deg/s araliginda

    def __init__(self, bus=1, address=MPU_ADDRESS):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.addr = address
        self.bus.write_byte_data(self.addr, self.PWR_MGMT_1, 0x00)   # uyandir
        time.sleep(0.1)
        self.bus.write_byte_data(self.addr, self.GYRO_CONFIG, 0x00)  # +-250 deg/s
        self.bias = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self._t = time.monotonic()
        self.calibrate()

    def _raw(self):
        d = self.bus.read_i2c_block_data(self.addr, self.GYRO_XOUT_H, 6)
        vals = []
        for i in range(0, 6, 2):
            x = (d[i] << 8) | d[i + 1]
            vals.append(x - 65536 if x > 32767 else x)
        return [v / self.LSB_PER_DPS for v in vals]

    def calibrate(self, seconds=1.0):
        """Araba HAREKETSIZKEN sifir hatasini (bias) olc."""
        samples = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            samples.append(self._raw())
            time.sleep(0.01)
        self.bias = [sum(s[i] for s in samples) / len(samples) for i in range(3)]

    def read(self):
        """(gx, gy, gz) deg/s ve yaw (derece, acilistan beri toplam donus)."""
        g = [a - b for a, b in zip(self._raw(), self.bias)]
        now = time.monotonic()
        self.yaw += g[2] * (now - self._t)
        self._t = now
        return g, self.yaw

    def close(self):
        self.bus.close()


class CarHardware:
    """Gercek araba. IMU calismazsa araba yine calisir (gyro = None)."""

    def __init__(self):
        self.motors = Motors()
        self.tof = ToFArray()
        try:
            self.imu = MPU6050()
        except OSError as e:
            print(f'UYARI: MPU-6050 acilamadi ({e}). Jiroskopsuz devam ediyorum. imu_test.py ile kontrol et.')
            self.imu = None

    def drive(self, v, w):
        self.motors.drive(v, w)

    def read_ranges(self):
        return self.tof.read()

    def read_gyro(self):
        if self.imu is None:
            return None, None
        try:
            return self.imu.read()
        except OSError:
            return None, None

    def tick(self, dt):
        pass   # gercek dunya kendi kendine ilerler

    def close(self):
        self.motors.close()
        self.tof.close()
        if self.imu:
            self.imu.close()


class SimHardware:
    """Donanim yokken (laptopta) deneme: pai_gym'in 2D dunyasi araba gibi davranir.

    physical-ai deposu gerekir (--repo). Boylece sunucuyu robot olmadan test edebilirsin.
    """

    def __init__(self, scenario=None, seed=None):
        import numpy as np
        from pai_gym.world import World, default_obstacles
        from pai_gym.scenarios import load_scenario
        obstacles = default_obstacles() if scenario is None else load_scenario(scenario)[1]
        self.world = World(obstacles=obstacles, rng=np.random.default_rng(seed))
        self.world.place_robot(*self.world.random_free_pose())
        self.v = self.w = 0.0
        self.yaw = 0.0
        self.crashes = 0

    def drive(self, v, w):
        self.v, self.w = v, w

    def read_ranges(self):
        return [float(x) for x in self.world.read_tof()]

    def read_gyro(self):
        return [0.0, 0.0, math.degrees(self.w)], self.yaw

    def tick(self, dt):
        self.world.step(self.v, self.w, dt)
        self.yaw += math.degrees(self.w) * dt
        if self.world.collided():                 # carpti: say ve baska yere koy
            self.crashes += 1
            self.world.place_robot(*self.world.random_free_pose())

    def close(self):
        pass
