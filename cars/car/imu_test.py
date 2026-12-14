"""MPU-6050 teshis betigi: "hep 0 okuyor" sorununu adim adim bulur.

    python3 imu_test.py

En sik nedenler (sirayla):
  1) Sensor UYKU modunda: MPU-6050 acilista uyur ve uyandirilmazsa tum degerler 0 gelir.
     Cozum: PWR_MGMT_1 (0x6B) register'ina 0 yaz. Bu betik ve hardware.py bunu yapar.
  2) I2C'de hic gorunmuyor (0x68 yok): VCC/GND/SDA/SCL kablosu, gevsek jumper, lehim.
     `i2cdetect -y 1` ile 0x68 gorunmeli (ToF'lar 0x30 0x31 0x32'de).
  3) AD0 pini 3.3V'a degiyorsa adres 0x69 olur.
  4) Sahte/klon cip: WHO_AM_I 0x68 yerine 0x70, 0x72 ya da 0x98 doner. Genelde yine calisir.
VCC'yi ASLA 5V'a baglama: GPIO'lara 5V sinyal gider.
"""
import time

try:
    from smbus2 import SMBus
except ImportError:
    raise SystemExit('smbus2 yok: sudo apt install -y python3-smbus2')

PWR_MGMT_1, WHO_AM_I, ACCEL_XOUT_H, GYRO_XOUT_H = 0x6B, 0x75, 0x3B, 0x43


def words(bus, addr, reg, n=3):
    d = bus.read_i2c_block_data(addr, reg, n * 2)
    out = []
    for i in range(0, n * 2, 2):
        x = (d[i] << 8) | d[i + 1]
        out.append(x - 65536 if x > 32767 else x)
    return out


def main():
    bus = SMBus(1)
    found = []
    for addr in (0x68, 0x69):
        try:
            bus.read_byte_data(addr, WHO_AM_I)
            found.append(addr)
        except OSError:
            pass
    if not found:
        print('ADIM 1 BASARISIZ: 0x68 ya da 0x69 adresinde cihaz YOK.')
        print('  -> Kablolari kontrol et (VCC 3.3V, GND, SDA pin 3, SCL pin 5). `i2cdetect -y 1` calistir.')
        print('  -> MPU modulunun uzerindeki LED yaniyor mu? Yanmiyorsa guc gelmiyor.')
        return
    addr = found[0]
    who = bus.read_byte_data(addr, WHO_AM_I)
    print(f'ADIM 1 TAMAM: cihaz 0x{addr:02x} adresinde. WHO_AM_I = 0x{who:02x}'
          + ('' if who == 0x68 else '  (klon cip olabilir, genelde sorun degil)'))

    pwr = bus.read_byte_data(addr, PWR_MGMT_1)
    print(f'ADIM 2: PWR_MGMT_1 = 0x{pwr:02x} ->', 'UYKU MODUNDA (bu yuzden 0 okunuyordu!)' if pwr & 0x40 else 'uyanik')
    print('  uyandirmadan once ivme:', words(bus, addr, ACCEL_XOUT_H), ' gyro:', words(bus, addr, GYRO_XOUT_H))

    bus.write_byte_data(addr, PWR_MGMT_1, 0x00)
    time.sleep(0.1)
    print('ADIM 3: uyandirildi. 3 sn boyunca okuyorum, arabayi elinle dondur:')
    for _ in range(15):
        ax, ay, az = words(bus, addr, ACCEL_XOUT_H)
        gx, gy, gz = words(bus, addr, GYRO_XOUT_H)
        print(f'  ivme(g)= {ax / 16384:5.2f} {ay / 16384:5.2f} {az / 16384:5.2f}   '
              f'gyro(deg/s)= {gx / 131:7.2f} {gy / 131:7.2f} {gz / 131:7.2f}')
        time.sleep(0.2)
    print('Duz dururken ivmenin bir ekseni ~1.00 g olmali. Hepsi hala 0 ise modul bozuk olabilir.')
    bus.close()


if __name__ == '__main__':
    main()
