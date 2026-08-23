#!/usr/bin/env bash
# 2018-2026の全シーズンを取得する。
# 2020年はCOVIDで7/23開幕・60試合のため、他年と同じ暦の窓では1ヶ月分しか取れない。
# 2020だけ実シーズン期間・低しきい値で取得し、比較時は別扱いにする(--exclude-2020)。
set -u
PY="${PYTHON:-python}"
cd "$(dirname "$0")"

for YEAR in 2021 2022 2023 2024 2025; do
  OUT="../data/at_bat_sequences_${YEAR}.parquet"
  if [ -f "$OUT" ]; then echo "skip ${YEAR} (already exists)"; continue; fi
  echo "=== ${YEAR} ==="
  "$PY" -u fetch_data.py --start "${YEAR}-03-25" --end "${YEAR}-08-22" \
    --min-pitches 1000 --out "$OUT" 2>&1 \
    | grep -viE "futurewarning|data_copy|warnings.warn|final_data|UserWarning|nice request|recommend|gremlins|disconnect|caching|really long|subqueries" \
    | tr '\r' '\n' | grep -vE "^\s*[0-9]+%\|"
done

# 2020: 実シーズン期間(7/23-9/27)、球数しきい値も期間比で下げる
OUT2020="../data/at_bat_sequences_2020.parquet"
if [ -f "$OUT2020" ]; then
  echo "skip 2020 (already exists)"
else
  echo "=== 2020 (COVID短縮シーズン: 7/23-9/27, min-pitches 400) ==="
  "$PY" -u fetch_data.py --start "2020-07-23" --end "2020-09-27" \
    --min-pitches 400 --out "$OUT2020" 2>&1 \
    | grep -viE "futurewarning|data_copy|warnings.warn|final_data|UserWarning|nice request|recommend|gremlins|disconnect|caching|really long|subqueries" \
    | tr '\r' '\n' | grep -vE "^\s*[0-9]+%\|"
fi

echo
echo "=== 取得済みファイル ==="
ls -la ../data/at_bat_sequences_*.parquet
