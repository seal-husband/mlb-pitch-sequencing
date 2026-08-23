"""
「3つの速球が1つになった」を直接検証する。

各球種の「シーケンス上の役割」を、前方依存度行列の行(その球の後に何が来るか)と
列(その球の前に何が来るか)を連結したベクトルで表す。使用頻度の影響を除くため
単位ベクトルに正規化し、球種間のコサイン距離で役割の違いを測る。

速球族(FF/SI/FC)どうしの距離が年々縮んでいれば、速球変種が同一の役割に
収束している(=区別がなくなっている)ことになる。
"""
import argparse
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

from compare_years import load_sequences, aggregate_matrix

FB = ["FF", "SI", "FC"]


def role_vectors(M: pd.DataFrame) -> dict:
    """各球種の役割ベクトル = [その球の後に来る分布, その球の前に来る分布] を単位正規化"""
    out = {}
    for p in M.index:
        v = np.concatenate([M.loc[p].values, M[p].values])
        n = np.linalg.norm(v)
        out[p] = v / n if n > 0 else v
    return out


def cos_dist(a, b) -> float:
    return 1.0 - float(np.dot(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", default=[str(y) for y in range(2018, 2027)])
    parser.add_argument("--merge-st", action="store_true")
    parser.add_argument("--out-dir", default="../output")
    args = parser.parse_args()

    rows = []
    for yr in args.years:
        seqs, vocab = load_sequences(yr, args.merge_st)
        M = aggregate_matrix(seqs, vocab)
        R = role_vectors(M)

        # 使用率が低すぎる球種は役割ベクトルが不安定なので除外
        freq = pd.Series([p for s in seqs for p in s]).value_counts(normalize=True)
        live = [p for p in vocab if freq.get(p, 0) >= 0.02]
        fb = [p for p in live if p in FB]
        os_ = [p for p in live if p not in FB]

        def mean_dist(group):
            ds = [cos_dist(R[a], R[b]) for i, a in enumerate(group) for b in group[i + 1:]]
            return float(np.mean(ds)) if ds else np.nan

        cross = [cos_dist(R[a], R[b]) for a in fb for b in os_]
        rows.append({
            "年": yr,
            "速球族n": len(fb), "変化球n": len(os_),
            "速球族どうし": round(mean_dist(fb), 4),
            "変化球どうし": round(mean_dist(os_), 4),
            "速球×変化球": round(float(np.mean(cross)), 4) if cross else np.nan,
        })
        print(f"  {yr} 処理済み  速球族={fb}")

    t = pd.DataFrame(rows).set_index("年")
    t["速球族/変化球"] = (t["速球族どうし"] / t["変化球どうし"]).round(3)

    print("\n=== 役割ベクトル間の平均コサイン距離(小さいほど役割が似ている) ===")
    print(t.to_string())

    print("\n=== 年との単調性(2020を除外) ===")
    ys = [y for y in t.index if y != "2020"]
    yi = [int(y) for y in ys]
    for c in ["速球族どうし", "変化球どうし", "速球×変化球", "速球族/変化球"]:
        v = t.loc[ys, c].astype(float).values
        r = stats.spearmanr(yi, v)
        chg = (v[-1] / v[0] - 1) * 100
        mark = "★" if r.pvalue < 0.05 else " "
        print(f" {mark} {c:12s} rho={r.statistic:+.3f} p={r.pvalue:.4f}  "
              f"2018→2026 {v[0]:.4f}→{v[-1]:.4f} ({chg:+6.1f}%)")

    print("\n=== 速球族の球種ペアごとの距離 ===")
    detail = []
    for yr in args.years:
        seqs, vocab = load_sequences(yr, args.merge_st)
        M = aggregate_matrix(seqs, vocab)
        R = role_vectors(M)
        d = {"年": yr}
        for i, a in enumerate(FB):
            for b in FB[i + 1:]:
                if a in R and b in R:
                    d[f"{a}-{b}"] = round(cos_dist(R[a], R[b]), 4)
        detail.append(d)
    dt = pd.DataFrame(detail).set_index("年")
    print(dt.to_string())
    for c in dt.columns:
        v = dt.loc[ys, c].astype(float).values
        r = stats.spearmanr(yi, v)
        mark = "★" if r.pvalue < 0.05 else " "
        print(f" {mark} {c}: rho={r.statistic:+.3f} p={r.pvalue:.4f}  "
              f"{v[0]:.4f}→{v[-1]:.4f} ({(v[-1]/v[0]-1)*100:+.1f}%)")

    t.to_csv(f"{args.out_dir}/role_convergence.csv", encoding="utf-8-sig")
    print(f"\nSaved -> {args.out_dir}/role_convergence.csv")


if __name__ == "__main__":
    main()
