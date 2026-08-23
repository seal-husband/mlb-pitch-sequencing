"""
Statcastから投手ごとの成績指標を算出する。

FanGraphs(403)もBaseball Reference(パース失敗)も使えないため、Statcastの生データから
直接計算する。被wOBA / 被xwOBA はStatcastが打席ごとに値を持っているのでそのまま集計できる。

xwOBA(打球の初速と角度から期待される成績)は運の影響を除いた投手の実力指標として
被wOBAより安定しており、エース選定の基準に適している。
"""
import argparse
import sys
import pandas as pd
from pybaseball import statcast, playerid_reverse_lookup
import pybaseball

sys.stdout.reconfigure(encoding="utf-8")
pybaseball.cache.enable()  # 再取得を避ける


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-03-25")
    parser.add_argument("--end", default="2026-08-22")
    parser.add_argument("--min-tbf", type=int, default=300, help="対戦打者数の下限")
    parser.add_argument("--out", default="../data/pitcher_stats_2026.csv")
    args = parser.parse_args()

    print(f"Fetching {args.start} -> {args.end} ...")
    df = statcast(start_dt=args.start, end_dt=args.end)
    print(f"  raw rows: {len(df):,}")

    # 打席単位に畳む(各打席の最終行が結果を持つ)
    df = df.dropna(subset=["game_pk", "at_bat_number", "pitcher"])
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    pa = df.groupby(["game_pk", "at_bat_number", "pitcher"], as_index=False).agg(
        events=("events", "last"),
        woba_value=("woba_value", "last"),
        woba_denom=("woba_denom", "last"),
        xwoba=("estimated_woba_using_speedangle", "last"),
        p_throws=("p_throws", "first"),
        pitches=("pitch_number", "max"),
    )
    pa = pa[pa["events"].notna()]  # 打席が完了したものだけ

    g = pa.groupby("pitcher")
    stats = pd.DataFrame({
        "TBF": g.size(),
        "K%": g["events"].apply(lambda s: (s == "strikeout").mean() * 100),
        "BB%": g["events"].apply(lambda s: s.isin(["walk", "hit_by_pitch"]).mean() * 100),
        "wOBA": g.apply(lambda d: d["woba_value"].sum() / d["woba_denom"].sum()
                        if d["woba_denom"].sum() > 0 else float("nan"), include_groups=False),
        "xwOBA": g["xwoba"].mean(),
        "投球数/打席": g["pitches"].mean(),
        "p_throws": g["p_throws"].first(),
    })
    stats["K-BB%"] = stats["K%"] - stats["BB%"]
    stats = stats[stats["TBF"] >= args.min_tbf]

    names = playerid_reverse_lookup(stats.index.tolist(), key_type="mlbam")
    names["name"] = (names["name_first"] + " " + names["name_last"]).str.title()
    stats = stats.merge(names.set_index("key_mlbam")["name"], left_index=True, right_index=True)

    stats = stats.sort_values("xwOBA")
    cols = ["name", "p_throws", "TBF", "K%", "BB%", "K-BB%", "wOBA", "xwOBA", "投球数/打席"]
    print(f"\n=== 被xwOBA上位25 (対戦打者{args.min_tbf}以上、{len(stats)}投手中) ===")
    print(stats[cols].head(25).round(3).to_string(index=False))

    stats.to_csv(args.out, encoding="utf-8-sig")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
