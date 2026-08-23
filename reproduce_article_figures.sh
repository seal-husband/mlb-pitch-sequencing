#!/usr/bin/env bash
# 記事「配球モデリングとその可視化」の図1〜3を再生成する。
#
# 初回はStatcastからのデータ取得に時間がかかる(1シーズンあたり3〜6分)。
# data/ に .parquet が既にあればその年の取得はスキップされる。
set -euo pipefail

PY="${PYTHON:-python}"
cd "$(dirname "$0")/src"
mkdir -p ../data ../output

fetch () {  # $1=年
  local out="../data/at_bat_sequences_$1.parquet"
  if [ -f "$out" ]; then echo "skip $1 (取得済み)"; return; fi
  echo "=== $1 のデータを取得中 ==="
  "$PY" -W ignore fetch_data.py --start "$1-03-25" --end "$1-08-22" \
        --min-pitches 1000 --out "$out"
}

for Y in 2018 2019 2025 2026; do fetch "$Y"; done

echo
echo "=== 図1: Kershaw / Snell (2018-19) ==="
"$PY" -W ignore compare_pitchers.py \
  --specs "2018,2019:Kershaw" "2018,2019:Snell" \
  --row-height 4.2 --out ../output/fig1_kershaw_snell.png \
  --title "図1  Clayton Kershaw と Blake Snell の配球パターン (2018-19)"

echo "=== 図2: Skenes / Skubal (2025) ==="
"$PY" -W ignore compare_pitchers.py \
  --specs "2025:Skenes" "2025:Skubal" \
  --row-height 4.2 --out ../output/fig2_skenes_skubal.png \
  --title "図2  Paul Skenes と Tarik Skubal の配球パターン (2025)"

echo "=== 図3: Misiorowski / Sánchez / 山本 (2026) ==="
"$PY" -W ignore compare_pitchers.py \
  --specs "2026:Misiorowski" "2026:Sánchez" "2026:Yamamoto" \
  --row-height 3.9 --out ../output/fig3_top3_2026.png \
  --title "図3  Misiorowski / Sánchez / 山本由伸 の配球パターン (2026)"

echo
echo "完了。 output/fig1_kershaw_snell.png, fig2_skenes_skubal.png, fig3_top3_2026.png"
