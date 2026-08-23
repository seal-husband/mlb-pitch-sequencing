"""
配球の順序構造の年次推移(2018-2026)。

compare_years.py は2〜3年の比較用。こちらは全年の系列を作り、
  (1) 隣接年差の分布 = ノイズ基準線を分布として得る
  (2) 2019 vs 2026 がその分布のどこに位置するかをパーセンタイルで判定
  (3) 順序シグナルの年次推移を見て、変化が連続か不連続かを判定
を行う。

注意: 2020年はCOVID短縮シーズン(7/23-9/27、他年と暦の窓が異なり打席数も約半分)なので
既定では隣接年差の計算から外す(--include-2020 で含められる)。
"""
import argparse
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from compare_years import (load_sequences, aggregate_matrix, shuffle_null,
                            asymmetry_vector)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+",
                         default=[str(y) for y in range(2018, 2027)])
    parser.add_argument("--merge-st", action="store_true",
                         help="全年でST->SLに統合(分類変更の影響を除く)")
    parser.add_argument("--include-2020", action="store_true",
                         help="COVID短縮シーズンの2020を隣接年差に含める")
    parser.add_argument("--out-dir", default="../output")
    args = parser.parse_args()

    obs, null, excess = {}, {}, {}
    for yr in args.years:
        seqs, vocab = load_sequences(yr, args.merge_st)
        M = aggregate_matrix(seqs, vocab)
        Mn = aggregate_matrix(shuffle_null(seqs), vocab)
        obs[yr] = asymmetry_vector(M, vocab)
        null[yr] = asymmetry_vector(Mn, vocab)
        excess[yr] = obs[yr] - null[yr]
        print(f"  {yr}: {len(seqs):,}打席 処理済み")

    E = pd.DataFrame(excess)
    E.to_csv(f"{args.out_dir}/ordering_signal_all_years.csv", encoding="utf-8-sig")

    print("\n=== 順序構造の全体的な強さ(平均絶対値) ===")
    for yr in args.years:
        v = E[yr].dropna()
        tag = "  ※COVID短縮" if yr == "2020" else ""
        print(f"  {yr}: {v.abs().mean():.4f}  (測定できたペア {len(v)}){tag}")

    # 隣接年差の分布 = ノイズ基準線
    calc_years = [y for y in args.years if args.include_2020 or y != "2020"]
    print(f"\n=== 隣接年差の分布(ノイズ基準線) ===")
    adj = []
    for a, b in zip(calc_years, calc_years[1:]):
        both = E[[a, b]].dropna()
        d = (both[b] - both[a]).abs().mean()
        adj.append({"ペア": f"{a}-{b}", "平均絶対差": round(d, 4), "n": len(both)})
        print(f"  {a}-{b}: {d:.4f}  (n={len(both)})")
    adj = pd.DataFrame(adj)
    base = adj["平均絶対差"]
    print(f"\n  中央値 {base.median():.4f}   平均 {base.mean():.4f}   "
          f"最小 {base.min():.4f}   最大 {base.max():.4f}")

    # 検証したい比較がこの分布のどこにあるか
    print(f"\n=== 判定 ===")
    for a, b in [("2019", "2026"), ("2018", "2026"), ("2021", "2026")]:
        if a not in E.columns or b not in E.columns:
            continue
        both = E[[a, b]].dropna()
        d = (both[b] - both[a]).abs().mean()
        pct = (base < d).mean() * 100
        r = both[a].corr(both[b])
        print(f"  {a} vs {b}: 平均絶対差 {d:.4f}  相関 {r:.3f}  "
              f"-> 隣接年分布の上位 {100-pct:.0f}%点 (基準中央値の {d/base.median():.2f}倍)")

    # 経年変化が連続か不連続か
    print(f"\n=== 前年からの変化量(不連続点の検出) ===")
    for row in adj.itertuples():
        bar = "#" * int(row.平均絶対差 / base.max() * 40)
        flag = "  <- 突出" if row.平均絶対差 > base.median() * 2 else ""
        print(f"  {row.ペア}: {row.平均絶対差:.4f} {bar}{flag}")

    # 主要ペアの推移
    print(f"\n=== 変動の大きい球種ペアの推移 ===")
    common = E[calc_years].dropna()
    if not common.empty:
        span = (common[calc_years[-1]] - common[calc_years[0]]).abs().sort_values(ascending=False)
        for pair in span.head(6).index:
            vals = "  ".join(f"{y}:{common.loc[pair, y]:+.3f}" for y in calc_years)
            print(f"  {pair:8s} {vals}")

    print(f"\nSaved -> {args.out_dir}/ordering_signal_all_years.csv")


if __name__ == "__main__":
    main()
