# Physical AI – 11/12. Sınıf Robotik Projesi

---

## Bu kopya hakkinda

Bu depo, Sedat Yalcin'in [yalcins/physical-ai](https://github.com/yalcins/physical-ai) projesinin ozel bir kopyasidir.
Orijinal kod ve gecmis aynen duruyor (`upstream`). Bizim eklediklerimiz `cars/` klasorunde:

- `cars/car/`: Raspberry Pi arabalar (L298N, VL53L0X/VL53L1X, MPU-6050) icin istemci
- `cars/server/`: merkezi beyin sunucusu (iki araba + NPC)
- `cars/training/multi_car/`: iki arabanin AYNI arenada, AYNI beyinle egitildigi cok arabali simulator (PPO)

Kurulum ve kullanim: [cars/README.md](cars/README.md)
