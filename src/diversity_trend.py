"""
「速球比率の低下 -> 変化球どうしの組合せの多様化 -> クラスタ数の増加」という仮説を検証する。

順序構造の強さ(非対称性)とは別の量として、遷移の「多様性」を測る。
打席内の連続する2球(バイグラム)を速球系/変化球で4分類し、各カテゴリ内で
実際に使われている球種ペアの実効種類数 2^H を年次で追う。

クラスタ数への含意は、実効配列数 2^H(配列分布のエントロピー)から
論文の解像度(1クラスタあたり実効配列222.6 = 3117/14)に換算して示す。
BICも安定性もK決定に使えないため、これはあくまで代理指標。
"""
import argparse
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from build_features import collapse_rare_pitches, CORE_PITCHES

FB = {"FF", "SI", "FC"}
PAPER_RESOLUTION = 3117 / 14  # 2018年の実効配列数 / 論文のK


def H(p) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def eff(counts) -> float:
    """実効種類数 = 2^エントロピー"""
    s = np.asarray(counts, dtype=float).sum()
    return 2 ** H(np.asarray(counts, dtype=float) / s) if s > 0 else 0.0


def load(year: str, merge_st: bool) -> pd.Series:
    df = pd.read_parquet(f"../data/at_bat_sequences_{year}.parquet")
    s = collapse_rare_pitches(df["pitch_seq"])
    vocab = set(CORE_PITCHES)
    if merge_st:
        s = s.apply(lambda x: ["SL" if p == "ST" else p for p in x])
        vocab.discard("ST")
    s = s.apply(lambda x: [p for p in x if p in vocab])
    return s[s.apply(len) >= 2]


def bigram_stats(seqs: pd.Series) -> dict:
    """連続2球を速球系/変化球で4分類し、カテゴリ別の実効種類数を出す"""
    cats = {"速球→速球": {}, "速球→変化球": {}, "変化球→速球": {}, "変化球→変化球": {}}
    for s in seqs:
        for a, b in zip(s, s[1:]):
            key = ("速球" if a in FB else "変化球") + "→" + ("速球" if b in FB else "変化球")
            cats[key][f"{a}->{b}"] = cats[key].get(f"{a}->{b}", 0) + 1
    total = sum(sum(d.values()) for d in cats.values())
    out = {}
    for k, d in cats.items():
        n = sum(d.values())
        out[f"{k}_割合%"] = round(n / total * 100, 2)
        out[f"{k}_実効種類数"] = round(eff(list(d.values())), 2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", default=[str(y) for y in range(2018, 2027)])
    parser.add_argument("--merge-st", action="store_true")
    parser.add_argument("--out-dir", default="../output")
    args = parser.parse_args()

    rows = []
    for yr in args.years:
        s = load(yr, args.merge_st)
        pitches = [p for x in s for p in x]
        freq = pd.Series(pitches).value_counts(normalize=True)
        fb_share = sum(v for k, v in freq.items() if k in FB) * 100
        keys = s.apply(lambda x: "-".join(x))
        eff_seq = eff(keys.value_counts().values)
        row = {
            "年": yr, "打席": len(s),
            "速球系%": round(fb_share, 2),
            "変化球%": round(100 - fb_share, 2),
            "実効球種数": round(eff(freq.values), 2),
            "実効配列数": int(eff_seq),
            "含意K": round(eff_seq / PAPER_RESOLUTION, 1),
        }
        row.update(bigram_stats(s))
        rows.append(row)
        print(f"  {yr} 処理済み")

    t = pd.DataFrame(rows).set_index("年")
    print("\n=== 構成とシーケンス空間の推移 ===")
    print(t[["打席", "速球系%", "変化球%", "実効球種数", "実効配列数", "含意K"]].to_string())

    print("\n=== 連続2球のカテゴリ別 実効種類数 ===")
    cols = [c for c in t.columns if "実効種類数" in c]
    print(t[cols].to_string())

    print("\n=== カテゴリ別の出現割合(%) ===")
    cols2 = [c for c in t.columns if "割合%" in c]
    print(t[cols2].to_string())

    from scipy import stats
    print("\n=== 年との単調性(2020を除外) ===")
    ys = [y for y in t.index if y != "2020"]
    yi = [int(y) for y in ys]
    for c in ["速球系%", "実効球種数", "実効配列数", "含意K"] + cols:
        v = t.loc[ys, c].astype(float).values
        r = stats.spearmanr(yi, v)
        chg = (v[-1] / v[0] - 1) * 100 if v[0] else np.nan
        mark = "★" if r.pvalue < 0.05 else " "
        print(f" {mark} {c:22s} rho={r.statistic:+.3f} p={r.pvalue:.4f}  2018→2026 {chg:+6.1f}%")

    t.to_csv(f"{args.out_dir}/diversity_trend.csv", encoding="utf-8-sig")
    print(f"\nSaved -> {args.out_dir}/diversity_trend.csv")


if __name__ == "__main__":
    main()
