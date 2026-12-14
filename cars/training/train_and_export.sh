#!/usr/bin/env bash
# Merkezi modeli egit (PPO, simulasyonda) ve sunucuya gonder.
# Ayni yontem: yalcins/physical-ai (PPO + Stable-Baselines3 + gercege benzetme bozukluklari),
# Duckietown'daki sim-to-real PPO calismalari da bu yolu izler.
#
# Kullanim (laptop/Mac'te ya da sunucu Pi'de, physical-ai deposu ve .venv kurulu olmali):
#   bash train_and_export.sh                       # 500 bin adim, sonra policy_latest.json uretir
#   STEPS=100000 bash train_and_export.sh          # hizli deneme
#   SERVER=pi@10.0.104.45 bash train_and_export.sh # bitince sunucuya kopyala (scp)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO:-$HOME/physical-ai}"
STEPS="${STEPS:-500000}"
RADIUS="${RADIUS:-0.11}"           # m: arabanin merkezinden en uzak koseye (CETVELLE OLC)
SCENARIO="${SCENARIO:-$HERE/doruk_arena.json}"
NAME="${NAME:-doruk-ppo-$((STEPS / 1000))k-f3}"
SERVER="${SERVER:-}"
SERVER_DIR="${SERVER_DIR:-robot-server/server}"

KW="{\"scenario\": \"$SCENARIO\", \"randomize\": true, \"robot_radius\": $RADIUS}"

cd "$REPO/pai_gym"
echo ">> Egitim: $STEPS adim, senaryo $SCENARIO"
python train.py --steps "$STEPS" --frames 3 --out "models/$NAME" --env-kwargs "$KW"

echo ">> Olcum (100 bolum) + disa aktarma"
python evaluate.py --id "$NAME" --name "$NAME" --model "models/$NAME" --frames 3 \
    --steps "$STEPS" --env-kwargs "$KW" --export --episodes 100

cp "$REPO/docs/data/policy_latest.json" "$HERE/policy_latest.json"
echo ">> Model: $HERE/policy_latest.json"

if [ -n "$SERVER" ]; then
    scp "$HERE/policy_latest.json" "$SERVER:$SERVER_DIR/policy_latest.json"
    echo ">> Sunucuya gonderildi. Calisan brain_server.py 2 sn icinde yeni modeli yukler."
fi
