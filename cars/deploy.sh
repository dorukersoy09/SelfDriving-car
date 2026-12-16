#!/usr/bin/env bash
# Kodu bu depodan Pi'lere kopyala. Mac'te, deponun kok klasorunden calistir:
#   bash cars/deploy.sh                 # sunucu + iki araba
#   bash cars/deploy.sh server          # sadece sunucu
#   bash cars/deploy.sh car1            # sadece car1
# IP'ler asagida; degisirse burayi ve cars/server/fleet.json'u guncelle.
# Calisan programlara dokunmaz: sunucu yeni modeli 2 sn icinde kendisi yukler,
# araba istemcisini yeniden baslatman gerekir.
set -euo pipefail

SERVER="${SERVER:-pi@10.0.104.45}"
CAR1="${CAR1:-pi@10.0.104.38}"
CAR2="${CAR2:-pi@10.0.104.29}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"      # depo koku
WHAT="${1:-all}"

deploy_server() {
    echo ">> Sunucu ($SERVER): server/ + pai_robot/"
    ssh "$SERVER" 'mkdir -p ~/robot-server/server ~/robot-server/pai_robot'
    scp -q "$ROOT"/cars/server/*.py "$ROOT"/cars/server/*.json "$ROOT"/cars/server/brain.service "$SERVER":robot-server/server/
    scp -q "$ROOT"/pai_robot/*.py "$SERVER":robot-server/pai_robot/
    echo "   tamam (model: $(python3 -c "import json;print(json.load(open('$ROOT/cars/server/policy_latest.json'))['name'])"))"
}

deploy_car() {   # $1 = ssh hedefi
    echo ">> Araba ($1): car/"
    ssh "$1" 'mkdir -p ~/car'
    scp -q "$ROOT"/cars/car/*.py "$ROOT"/cars/car/car.service "$1":car/
    echo "   tamam (calisan car_client varsa yeniden baslat)"
}

case "$WHAT" in
    all)    deploy_server; deploy_car "$CAR1"; deploy_car "$CAR2" ;;
    server) deploy_server ;;
    car1)   deploy_car "$CAR1" ;;
    car2)   deploy_car "$CAR2" ;;
    *)      echo "kullanim: deploy.sh [all|server|car1|car2]"; exit 1 ;;
esac
