"""
年度間で「投手間に共通する配球パターン」が変化したかを検証する。

論文のスコープ(投手横断の共通パターン発見)に沿って、年度ごとの集約前方依存度行列を比較する。
クラスタリングを経由しないのでK選択の問題を回避できる。

2つの要因を分離する:
  (1) 球種構成の変化(スイーパー増加など) = 何を投げるか
  (2) 並べ方の変化                       = 同じ持ち球をどう順序づけるか
論文が問題にするのは(2)。打席内で球種をシャッフルした帰無モデルは構成を保ったまま
順序情報だけを壊すので、observed - null が(2)に対応する順序固有の信号になる。

対照設計: 変化がないはずの年同士(2018 vs 2019)の差を先に測り、
2026年との差がそれを超えるかで判定する。
"""
import argparse
import sys
import numpy as np
import pandas as pd
from sgt import SGT

sys.stdout.reconfigure(encoding="utf-8")

from build_features import collapse_rare_pitches, CORE_PITCHES


def load_sequences(year: str, merge_st: bool = False) -> pd.Series:
    df = pd.read_parquet(f"../data/at_bat_sequences_{year}.parquet")
    s = collapse_rare_pitches(df["pitch_seq"])
    vocab = list(CORE_PITCHES)
    if merge_st:
        # STは2023年頃に導入されたラベル。2026年の"SL"は横滑り球を除いた狭い集合であり、
        # 2018年の"SL"とは中身が違う。全年でST->SLに統合すれば、この分類変更に
        # 由来する見かけの変化を消して、戦略の変化だけを見られる。
        s = s.apply(lambda x: ["SL" if p == "ST" else p for p in x])
        vocab = [p for p in vocab if p != "ST"]
    s = s.apply(lambda x: [p for p in x if p in vocab])
    return s[s.apply(len) >= 2], vocab


def aggregate_matrix(sequences: pd.Series, vocab: list, kappa: float = 1.0) -> pd.DataFrame:
    """同一配列は同一行列になるので、ユニーク配列だけ計算して出現回数で加重平均する"""
    keys = sequences.apply(lambda s: "-".join(s))
    counts = keys.value_counts()
    sgt = SGT(alphabets=list(vocab), kappa=kappa, lengthsensitive=False, flatten=False)
    total = np.zeros((len(vocab), len(vocab)))
    for key, c in counts.items():
        total += sgt.fit(key.split("-")).values * c
    return pd.DataFrame(total / counts.sum(), index=vocab, columns=vocab)


def shuffle_null(sequences: pd.Series, seed: int = 0) -> pd.Series:
    """打席内で球種をシャッフル。構成は保存され順序だけ壊れる。"""
    rng = np.random.default_rng(seed)
    return sequences.apply(lambda s: list(rng.permutation(s)))


def asymmetry_vector(M: pd.DataFrame, vocab: list, min_flow_ratio: float = 0.05) -> pd.Series:
    """全球種ペアの非対称度。流量が小さすぎるペアは0/0発散を避けるため除外(NaN)。"""
    off = [M.loc[u, v] for u in vocab for v in vocab if u != v]
    min_flow = max(off) * min_flow_ratio
    out = {}
    for i, a in enumerate(vocab):
        for b in vocab[i + 1:]:
            w_ab, w_ba = M.loc[a, b], M.loc[b, a]
            tot = w_ab + w_ba
            out[f"{a}-{b}"] = (w_ab - w_ba) / tot if tot >= min_flow else np.nan
    return pd.Series(out)


def compare(v1: pd.Series, v2: pd.Series, label: str) -> dict:
    both = pd.concat([v1, v2], axis=1).dropna()
    if both.empty:
        return {"比較": label, "共通ペア数": 0}
    r = both.iloc[:, 0].corr(both.iloc[:, 1])
    return {
        "比較": label,
        "共通ペア数": len(both),
        "相関": round(r, 4),
        "平均絶対差": round((both.iloc[:, 0] - both.iloc[:, 1]).abs().mean(), 4),
        "最大絶対差": round((both.iloc[:, 0] - both.iloc[:, 1]).abs().max(), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", default=["2018", "2019", "2026"])
    parser.add_argument("--merge-st", action="store_true", help="全年でST->SLに統合し、分類変更の影響を除く")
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
        freq = pd.Series([p for s in seqs for p in s]).value_counts(normalize=True)
        print(f"{yr}: {len(seqs):,}打席  上位球種 " +
              ", ".join(f"{p} {v*100:.1f}%" for p, v in freq.head(4).items()))
        M.to_csv(f"{args.out_dir}/fwd_matrix_{yr}.csv", encoding="utf-8-sig")

    def table(d, title):
        print(f"\n=== {title} ===")
        rows = []
        ys = args.years
        for i, a in enumerate(ys):
            for b in ys[i + 1:]:
                rows.append(compare(d[a], d[b], f"{a} vs {b}"))
        t = pd.DataFrame(rows)
        print(t.to_string(index=False))
        return t

    table(obs, "観測された非対称度の年度間比較(構成の変化を含む)")
    t_ex = table(excess, "順序固有の信号 observed-null の年度間比較(構成の影響を除去)")

    print("\n=== 判定 ===")
    ctrl = t_ex[t_ex["比較"] == f"{args.years[0]} vs {args.years[1]}"]
    if not ctrl.empty:
        c = ctrl.iloc[0]
        print(f"対照(変化がないはずの年同士) {c['比較']}: 相関 {c['相関']}, 平均絶対差 {c['平均絶対差']}")
        for _, row in t_ex.iterrows():
            if row["比較"] == c["比較"]:
                continue
            verdict = ("対照と同水準 -> 変化を主張できない"
                       if row["平均絶対差"] <= c["平均絶対差"] * 1.5
                       else "対照を明確に超える -> 変化あり")
            print(f"  {row['比較']}: 相関 {row['相関']}, 平均絶対差 {row['平均絶対差']}  -> {verdict}")

    print("\n=== 順序固有の信号が大きい球種ペア(2026年) ===")
    last = args.years[-1]
    top = excess[last].dropna().abs().sort_values(ascending=False).head(8)
    for pair in top.index:
        vals = "  ".join(f"{y}:{excess[y].get(pair, np.nan):+.3f}" for y in args.years)
        print(f"  {pair:8s} {vals}")

    pd.DataFrame(excess).to_csv(f"{args.out_dir}/ordering_signal_by_year.csv", encoding="utf-8-sig")
    print(f"\nSaved -> {args.out_dir}/ordering_signal_by_year.csv")


if __name__ == "__main__":
    main()
