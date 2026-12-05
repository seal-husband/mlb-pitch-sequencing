"""
投手IDに名前を付ける(fetch_data.py と pitcher_stats.py が共通で使う)。

まず pybaseball の playerid_reverse_lookup(Chadwick Register)を引く。これは GitHub から
登録表をダウンロードするため、ネットワークの制限などで失敗することがある。失敗したとき、
または表に載っていない投手がいるときは、Statcast の生データにある player_name 列
("Kershaw, Clayton" の形。投球データでは投手の名前)で補う。

どちらの場合も "clayton kershaw" と同じ形(名 姓、小文字)にそろえるので、後段の
.str.title() や部分一致の検索はそのまま動く。
"""
import pandas as pd
from pybaseball import playerid_reverse_lookup


def _from_statcast(raw: pd.DataFrame, ids) -> pd.DataFrame:
    """Statcast の player_name("姓, 名")から name_first / name_last を作る"""
    if "player_name" not in raw.columns:
        return pd.DataFrame(columns=["key_mlbam", "name_first", "name_last"])
    s = (raw.loc[raw["pitcher"].isin(ids), ["pitcher", "player_name"]]
         .dropna().drop_duplicates("pitcher"))
    parts = s["player_name"].str.split(", ", n=1, expand=True).reindex(columns=[0, 1])
    return pd.DataFrame({
        "key_mlbam": s["pitcher"].astype(int).values,
        "name_first": parts[1].fillna("").str.lower().values,
        "name_last": parts[0].fillna("").str.lower().values,
    })


def lookup(ids, raw: pd.DataFrame) -> pd.DataFrame:
    """ids(MLBAM ID)の名前表 [key_mlbam, name_first, name_last] を返す"""
    ids = [int(i) for i in ids]
    try:
        names = playerid_reverse_lookup(ids, key_type="mlbam")[["key_mlbam", "name_first", "name_last"]]
    except Exception as e:                       # 登録表を取得できない(ネットワーク・形式の変化など)
        print(f"  [warn] 選手名の表(Chadwick)を取得できなかったため、Statcast の player_name で補う: {e!r}")
        names = pd.DataFrame(columns=["key_mlbam", "name_first", "name_last"])
    missing = sorted(set(ids) - set(names["key_mlbam"].dropna().astype(int)))
    if missing:
        names = pd.concat([names, _from_statcast(raw, missing)], ignore_index=True)
    names = names.dropna(subset=["key_mlbam"]).astype({"key_mlbam": "int64"})
    return names.drop_duplicates("key_mlbam").reset_index(drop=True)
