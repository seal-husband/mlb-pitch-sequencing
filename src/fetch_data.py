"""
Statcastから投球データを取得し、打席単位の球種シーケンスに変換して保存する。
論文 "Decoding MLB Pitch Sequencing Strategies via Directed Graph Embeddings" の
再現用データ取得スクリプト。
"""
import argparse
import sys
import pandas as pd
import pyarrow.parquet as pq
from pybaseball import statcast
import pitcher_names

sys.stdout.reconfigure(encoding="utf-8")  # Windowsのcp932コンソールでも投手名(José等)を表示できるようにする

# 稀なラベル/表記ゆれのみ正規化する。
# ST(スイーパー)やSV(スラーブ)は2020年代に定着した独立球種で、SLとは軌道が明確に異なるため
# 論文(2015-19年データ・ST未導入)とは違い、あえて別球種として残す。
PITCH_TYPE_MAP = {
    "FO": "FS",  # フォークはスプリットに統合(Statcast上ほぼ同義)
    "KN": "KN", "EP": "EP", "SC": "SC",
}
# 分析対象外にする球種(意図球でない/極端に稀)
EXCLUDE_PITCH_TYPES = {"PO", "IN", "AB", "UN", "FA", ""}


def fetch_statcast(start_dt: str, end_dt: str) -> pd.DataFrame:
    print(f"Fetching Statcast data {start_dt} -> {end_dt} ...")
    df = statcast(start_dt=start_dt, end_dt=end_dt)
    print(f"  raw rows: {len(df):,}")
    return df


def read_raw(path: str, start_dt: str, end_dt: str, game_types) -> pd.DataFrame:
    """取得済みのシーズンファイルから、期間と試合種別で絞って読む"""
    print(f"Reading {path} ({start_dt} -> {end_dt}, game_type in {game_types}) ...")
    # statcast-data は列を Arrow 型のまま保存している。そのまま使うと、打席ごとの球種リストも
    # Arrow 型として書かれ、読み戻せなくなるので、pandas 標準の型で読む
    df = pq.read_table(path).to_pandas(ignore_metadata=True)
    d = pd.to_datetime(df["game_date"])
    df = df[(d >= start_dt) & (d <= end_dt) & df["game_type"].isin(game_types)]
    print(f"  raw rows: {len(df):,}")
    return df


def build_at_bat_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """各打席(game_pk, at_bat_number)ごとに、投球順の球種リストを作る"""
    df = df.dropna(subset=["pitch_type", "game_pk", "at_bat_number", "pitcher", "batter"])
    df = df.copy()
    df = df[~df["pitch_type"].isin(EXCLUDE_PITCH_TYPES)]
    # 生ラベルも残しておく: 後から球種の丸め方を変えたくなっても再取得せずに済む
    df["pitch_type_raw"] = df["pitch_type"]
    df["pitch_type_norm"] = df["pitch_type"].map(PITCH_TYPE_MAP).fillna(df["pitch_type"])

    # pitch_number は打席内での投球順（Statcastに含まれる）
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"])

    grouped = df.groupby(["game_pk", "at_bat_number", "pitcher", "batter"], as_index=False).agg(
        pitch_seq=("pitch_type_norm", list),
        pitch_seq_raw=("pitch_type_raw", list),
        zone_seq=("zone", list),
        stand=("stand", "first"),
        p_throws=("p_throws", "first"),
        events=("events", "last"),
        inning=("inning", "first"),
    )
    grouped["seq_len"] = grouped["pitch_seq"].apply(len)
    grouped = grouped[grouped["seq_len"] >= 2]  # 1球だけの打席は配列として意味が薄いので除外
    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-04-01")
    parser.add_argument("--end", default="2023-06-30")
    parser.add_argument("--out", default="../data/at_bat_sequences.parquet")
    parser.add_argument("--min-pitches", type=int, default=200,
                         help="この球数未満しか投げていない投手は分析対象から除外")
    parser.add_argument("--raw", default=None,
                        help="Savant から取らず、取得済みのシーズンファイル(statcast-data の "
                             "data/statcast_YYYY.parquet)から作る。--start/--end で日付を絞る")
    parser.add_argument("--game-types", default="R",
                        help="--raw のとき残す試合種別(カンマ区切り。R=レギュラー、F,D,L,W=ポストシーズン)")
    args = parser.parse_args()

    if args.raw:
        raw = read_raw(args.raw, args.start, args.end, args.game_types.split(","))
    else:
        raw = fetch_statcast(args.start, args.end)
    sequences = build_at_bat_sequences(raw)

    pitch_counts = raw.groupby("pitcher").size()
    qualified = pitch_counts[pitch_counts >= args.min_pitches].index
    sequences = sequences[sequences["pitcher"].isin(qualified)]

    # 投手名を付与(可読性のため)
    ids = sequences["pitcher"].unique().tolist()
    names = pitcher_names.lookup(ids, raw)
    names["pitcher_name"] = names["name_first"] + " " + names["name_last"]
    sequences = sequences.merge(
        names[["key_mlbam", "pitcher_name"]], left_on="pitcher", right_on="key_mlbam", how="left"
    )

    dist = pd.Series([p for seq in sequences["pitch_seq"] for p in seq]).value_counts(normalize=True)
    print("\n球種の内訳:")
    print((dist * 100).round(2).to_string())

    sequences.to_parquet(args.out, index=False)
    print(f"\nSaved {len(sequences):,} at-bat sequences from {sequences['pitcher'].nunique()} pitchers -> {args.out}")


if __name__ == "__main__":
    main()
