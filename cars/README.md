# Robot sunucusu: merkezi beyin + 2 araba + NPC

Bu klasör, referans aldığın [yalcins/physical-ai](https://github.com/yalcins/physical-ai) projesinin mimarisini senin donanımına (L298N, VL53L0X, MPU-6050) uyarlar.

```
        ┌───────────── Sunucu Pi (beyin) ─────────────┐
        │  brain_server.py                            │
        │   ├─ ortak PPO modeli (policy_latest.json)  │──► car1, car2  ("learner")
        │   ├─ NPC kuralı: rastgele + çarpmadan dolaş │──► npc1        ("npc")
        │   └─ logs/*.jsonl (tüm sensör verisi)       │
        └─────────────────────────────────────────────┘
                 ▲  UDP 5005, JSON, 20 Hz  │
  sol/orta/sağ mesafe + gyro               ▼  {"cmd":"drive","v":0.2,"w":0.0}
        ┌──────── Araba Pi'leri (gövde) ────────┐
        │  car_client.py + hardware.py          │
        │  0,5 sn komut gelmezse DURUR          │
        └───────────────────────────────────────┘

  Laptop/Mac (ya da sunucu Pi, daha yavaş): train_and_export.sh
  ► simülasyonda PPO eğitimi ► policy_latest.json ► sunucuya kopyala
```

## Hangi öğrenme yöntemi, neden?

Model bir dil modeli (LM) değil, küçük bir **sinir ağı politikası**. Girdisi son 3 ölçümdeki sol/orta/sağ mesafe (9 sayı), çıktısı 5 hareketten biri: ileri, sol-ileri, sağ-ileri, sola dön, sağa dön.

Eğitim **pekiştirmeli öğrenme (PPO)** ile, **simülasyonda** yapılır. Robot binlerce kez çarpa çarpa öğrenir. İleri gidince ödül alır, çarpınca büyük ceza alır. Sonra model gerçek arabaya taşınır (sim-to-real). Simülasyonda her bölümde motor hızı, gecikme ve sensör hatası rastgele bozulur (domain randomization), böylece model gerçek dünyanın kusurlarına dayanıklı olur.

Bu, referans projenin birebir yöntemi (Stable-Baselines3 PPO). Duckietown'daki sim-to-real çalışmaları da aynı yolu izler: [Kalapos ve ark., PPO + domain randomization ile Duckiebot](https://arxiv.org/abs/2012.07461), [çok-ajanlı RL'nin Duckietown'a aktarımı](https://arxiv.org/abs/2203.11653).

İki araba **aynı beyni** paylaşır. Her arabanın yalnızca kendi kısa hafızası (son 3 ölçüm) ayrıdır.

## Dosyalar

| Dosya | Nerede çalışır | Ne yapar |
|---|---|---|
| `car/hardware.py` | her araba | motorlar, 3 ToF, MPU-6050. **Kalibrasyon sayıları burada** |
| `car/car_client.py` | her araba | sensörleri sunucuya yollar, komutları uygular. `--test`, `--calibrate`, `--sim` |
| `car/imu_test.py` | araba | MPU-6050 "hep 0" sorununu teşhis eder |
| `server/brain_server.py` | sunucu Pi | ortak model + NPC kontrolü + kayıt |
| `server/fleet.json` | sunucu Pi | robotların IP'leri ve rolleri |
| `server/policy_latest.json` | sunucu Pi | eğitilmiş model: iki arabalı PPO, 2,5 milyon adım |
| `server/policy_single_500k.json` | sunucu Pi | eski tek arabalı model (karşılaştırma için) |
| `server/fleet_npc.json` | sunucu Pi | NPC eklenmiş örnek robot listesi |
| `server/brain.service`, `car/car.service` | Pi'ler | açılışta otomatik başlatma (isteğe bağlı) |
| `deploy.sh` | Mac | kodu ve modeli tek komutla Pi'lere kopyalar |
| `training/train_and_export.sh` | laptop | PPO eğitimi + ölçüm + dışa aktarma |
| `training/doruk_arena.json` | laptop | simülasyondaki platform (engeller, NPC) |

## 0. Kodu Pi'lere gönder (tek komut)

Mac'te, bu deponun kök klasöründe:

```bash
bash cars/deploy.sh            # sunucu + car1 + car2
bash cars/deploy.sh server     # sadece sunucu (ör. yeni model sonrası)
```

Sunucuya `server/` ve `pai_robot/` kopyalanır. `brain_server.py` `pai_robot`'u kendisi bulur, ayrıca physical-ai klonlamaya gerek yok. Arabalara `car/` kopyalanır.

## 1. Arabaları hazırla (her araba için bir kez)

Arabada (ekran+klavye ya da SSH ile):

```bash
sudo raspi-config        # Interface Options → I2C → Enable  (SSH de buradan açılır)
sudo apt install -y python3-gpiozero python3-smbus2 i2c-tools python3-venv
python3 -m venv --system-site-packages ~/carenv
~/carenv/bin/pip install adafruit-circuitpython-vl53l0x smbus2
```

Mac'ten dosyaları kopyala (bu klasörün bulunduğu yerde):

```bash
scp -r robot-server/car pi@10.0.104.38:~/
```

Sonra arabada sırayla:

```bash
cd ~/car
i2cdetect -y 1                                 # 0x68 (MPU) görünmeli; ToF'lar program açılınca 0x30-0x32 olur
~/carenv/bin/python imu_test.py                # MPU-6050 teşhisi (aşağıya bak)
~/carenv/bin/python car_client.py --test       # elini sensörlerin önüne tut, sayılar değişmeli
~/carenv/bin/python car_client.py --calibrate  # tekerlek hızını ölç, çıkan sayıyı hardware.py'ye yaz
~/carenv/bin/python car_client.py --name car1  # normal çalışma: sunucuyu bekler
```

`car_client.py --test` sırasında sol elini **solda** tutunca `sol=` değeri düşmeli. Düşmüyorsa `hardware.py` içindeki `XSHUT_PINS` sırası kablolarla uyuşmuyor demektir.

### Kalibrasyon neden şart?

Model simülasyonda "0,20 m/s ileri" diye düşünür. `hardware.py`'deki `MAX_WHEEL_SPEED` ve `WHEEL_SEPARATION` bunu doğru PWM'e çevirir. Yanlışsa araba simülasyondakinden çok hızlı gider ve frenlemeye vakit bulamaz. Şu üç ölçümü yap:

1. `WHEEL_SEPARATION`: iki tekerin ortası arası, cetvelle (metre).
2. `MAX_WHEEL_SPEED`: `--calibrate` komutu söyler.
3. `MIN_DUTY`: motorun dönmeye başladığı en küçük güç (genelde 0,25–0,40).

Araba düz gitmiyorsa `LEFT_SCALE` ya da `RIGHT_SCALE` değerini biraz düşür.

### MPU-6050 hep 0 okuyorsa

En sık neden **uyku modu**. MPU-6050 açılışta uyur ve `0x6B` registerına 0 yazılmadan bütün değerler 0 gelir. `hardware.py` ve `imu_test.py` bunu artık yapıyor. `imu_test.py` sırayla şunlara bakar: cihaz I2C'de var mı, uyku modunda mı, uyandırınca değerler değişiyor mu. VCC'yi pin 17'ye (3.3V) taşıdıysan iyi. **5V'a asla bağlama.**

IMU çalışmasa da sistem çalışır: gyro `null` gider, model zaten yalnızca mesafeleri kullanır. Gyro şimdilik kayda geçiyor. İleride modele girdi olarak eklenebilir (bkz. "Sonraki adımlar").

### Arabayı açılışta otomatik başlat (isteğe bağlı)

```bash
sudo tee /etc/systemd/system/car.service >/dev/null <<'EOF'
[Unit]
Description=Robot araba istemcisi
After=network-online.target
[Service]
User=pi
WorkingDirectory=/home/pi/car
ExecStart=/home/pi/carenv/bin/python car_client.py --name car1
Restart=always
[Install]
WantedBy=multi-user.target
EOF
sudo systemctl enable --now car
```

**Bu komutları arabanın kendi terminalinde çalıştır, Mac'te değil.** İkinci arabada `car1` yerine `car2` yaz.

## 2. NPC

NPC de aynı `car_client.py` programını çalıştırır (`--name npc1`). Farkı sunucuda: `fleet.json`'da `"role": "npc"` olan robotu sunucu rastgele ama çarpmadan dolaştırır (önde engel varsa boş tarafa döner, yoksa 1-3 saniyede bir yeni hareket seçer). Bu kural referans projedeki Pico NPC'leriyle aynı. Yeni NPC eklemek için `fleet.json`'a bir satır eklemen yeterli. `"speed": 0.8` NPC'yi yavaşlatır.

Sunucu kapanırsa NPC de durur. Sunucusuz dolaşsın istersen arabada `car_client.py --name npc1 --mode random` çalıştır.

## 3. Sunucu Pi

```bash
sudo apt install -y git python3-numpy
# Mac'ten:  scp -r robot-server pi@10.0.104.45:~/
cd ~/robot-server/server
nano fleet.json            # car2 ve npc1 IP'lerini yaz (arabada: hostname -I)
python3 brain_server.py --mode rule     # önce kuralla dene: araba düzgün tepki veriyor mu?
python3 brain_server.py                 # sonra öğrenmiş model ile
```

Ekranda her saniye her robotun mesafeleri, gyro değeri ve verilen komut görünür. **Ctrl+C tüm robotları durdurur.** Bir araba 0,5 saniye komut alamazsa kendisi de durur. Kayıtlar `server/logs/` klasörüne gider.

**İlk denemede arabayı havaya kaldır** (tekerlekler boşta dönsün) ve elinle engel göster. Tekerlekler doğru yöne dönüyorsa yere koy.

## 4. Modeli eğit (Mac'te önerilir; sunucu Pi'de 5-10 kat yavaş)

Önerilen yol iki arabalı eğitim (bölüm 5). Eski tek arabalı yol da duruyor:

```bash
git clone https://github.com/dorukersoy09/SelfDriving-car ~/SelfDriving-car
cd ~/SelfDriving-car && python3 -m venv .venv && source .venv/bin/activate
pip install torch && pip install -r pai_gym/requirements.txt
REPO=~/SelfDriving-car bash cars/training/train_and_export.sh                          # tek araba, ~10 dk
```

`server/policy_latest.json` artık iki arabalı simülatörde 2,5 milyon adım eğitilmiş model (bkz. bölüm 5). Eski tek arabalı model `server/policy_single_500k.json` olarak duruyor.

Sunucu yeni `policy_latest.json` dosyasını 2 saniye içinde kendiliğinden yükler, yeniden başlatmana gerek yok. `training/doruk_arena.json` dosyasına kendi platformundaki engelleri metre cinsinden yaz. `RADIUS=0.12` ile arabanın gerçek yarıçapını ver.

Robotsuz deneme (laptopta, 4 terminal; her araba kendi küçük simülasyon dünyasında gezer):

```bash
python car/car_client.py --name sim1 --sim --port 5101
python car/car_client.py --name sim2 --sim --port 5102
python car/car_client.py --name npc1 --sim --port 5103
python server/brain_server.py --fleet server/fleet_sim.json
```


## 5. İki arabayı birlikte eğit (çok arabalı simülatör)

`training/multi_car/` klasörü iki arabayı **aynı arenada, aynı beyinle** eğitir. NPC ve engeller de arenada.

**Kurallar (yön söylenmez):**
- Araba ileri gittikçe puan kazanır (gittiği yol kadar).
- Duvara, engele, NPC'ye ya da diğer arabaya çarparsa **-10 puan ve oyun biter**. O araba boş bir yere konur ve baştan başlar. Diğer araba devam eder.
- Araba sadece 3 mesafe sensörünü görür. Engellerden kaçmayı kendi kendine öğrenir, çünkü kaçmazsa oyun biter.

```bash
cd ~/SelfDriving-car/cars/training/multi_car
python train_multi.py --repo ~/SelfDriving-car --steps 1000000      # eğit (kesilirse: --resume ile devam)
python watch_multi.py --repo ~/SelfDriving-car                      # ayrı terminalde: CANLI izle
python watch_multi.py --repo ~/SelfDriving-car --mode random        # karşılaştırma: hiç bilmeyen arabalar
scp policy_multi.json pi@10.0.104.45:robot-server/server/policy_latest.json   # sunucuya gönder
```

`watch_multi.py` eğitim sırasında her 100 bin adımda bir yeni beyni yükler, robotların zamanla akıllandığını görürsün. `videos/` klasöründe önce/sonra videoları var.

**Sonuç (2,5 milyon adım):** 5'er dakikalık 5 denemede, araba başına dakikada **0,32 çarpma** (ortalama hayat ~3 dk). Motor/sensör bozuklukları açıkken **0,50 çarpma/dk**. Hiç bilmeyen (rastgele) arabalarda bu **6,5 çarpma/dk** (ortalama hayat 9 sn): yaklaşık **20 kat** daha az çarpma.

Eğitime kaldığı yerden devam etmek için: `cp checkpoint/ppo_multi.zip models/ppo_multi.zip && python train_multi.py --repo ~/SelfDriving-car --steps 1000000 --resume`

**Yöntemin adı:** PPO (Proximal Policy Optimization), pekiştirmeli öğrenme. İki araba tek ağı paylaştığı için buna *parametre paylaşımlı çok ajanlı PPO* denir (MAPPO ailesi).

## Bilinen farklar (gerçekte dikkat)

- **Sensör:** Simülasyon VL53L1X (4 m, 27°) varsayıyor. Seninkiler VL53L0X (yaklaşık 1,2–2 m). İstemci 2 m'nin ötesini "boş" sayıyor. Model zaten 1,5 m'den uzağını aynı görüyor, sorun beklemiyorum ama ilk testlerde gözle.
- **Sensör açıları:** Model sol/sağ sensörlerin ±30° baktığını varsayıyor. Seninkiler farklıysa ya sensörleri o açıya getir ya da söyle, simülasyonu senin açılarına uyarlayalım.
- **Platform:** Simülasyon 2 × 2 m duvarlı alan. Senin platformun farklı boyuttaysa söyle.
- **Gerçek dünyada öğrenme yok (henüz):** Model simülasyonda öğrenir, sunucu onu çalıştırır ve gerçek veriyi kaydeder. Referans projede de durum bu: gerçek robotta henüz model koşturulmamış. İlk gerçek denemeyi yapan siz olabilirsiniz.

## Sonraki adımlar

1. Kayıtlardaki (`logs/*.jsonl`) gerçek sensör değerlerini simülasyonla karşılaştırıp kalibre etmek.
2. Gyro'yu modele girdi yapmak (simülasyona da gyro eklenmeli).
3. Gerçek dünyada ince ayar: kayıtlardan çarpma anlarını bulup ceza vererek kısa bir ek eğitim.
