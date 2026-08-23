"""
クラスタ安定性によるK選択。

BICはこの埋め込みに対し極小値を持たない(K=200まで単調減少)ため使えない。
代わりに Ben-Hur らの安定性法を使う: データを2つの重複する部分集合に分けて別々に
クラスタリングし、重複部分での割当の一致度(Adjusted Rand Index)を測る。
自然なKでは分割の仕方によらず同じ構造が現れるためARIが高くなる。

検証設計: 論文の対象年(2018)で回してK≈14が出れば基準として妥当と言え、
同じ基準を2026年に適用した値が「2026年にとって適切なK」になる。
"""
import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from sgt import SGT

sys.stdout.reconfigure(encoding="utf-8")

from build_features import collapse_rare_pitches, compute_alphabet, CORE_PITCHES


def build_unique_embeddings(seq_path: str, kappa: float = 1.0) -> np.ndarray:
    """年度をまたいで比較できるよう、語彙をCORE_PITCHESに固定して埋め込む"""
    df = pd.read_parquet(seq_path)
    seqs = collapse_rare_pitches(df["pitch_seq"])
    seqs = seqs[seqs.apply(len) >= 2]
    # 中核9球種以外が残っていたら除く(年度による語彙差を吸収)
    seqs = seqs.apply(lambda s: [p for p in s if p in CORE_PITCHES])
    seqs = seqs[seqs.apply(len) >= 2]

    # 同一配列は同一埋め込みになるので、ユニーク配列に対してだけSGTを計算する
    keys = seqs.apply(lambda s: "-".join(s))
    uniq_seqs = keys.drop_duplicates()
    sgt = SGT(alphabets=list(CORE_PITCHES), kappa=kappa, lengthsensitive=False, flatten=True)
    X = np.array([sgt.fit(k.split("-")).values for k in uniq_seqs])
    return X, len(seqs), len(uniq_seqs)


def stability_curve(X: np.ndarray, k_values, n_trials: int = 5, frac: float = 0.6,
                    seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(X)
    rows = []
    for k in k_values:
        aris = []
        for t in range(n_trials):
            a = rng.choice(n, int(n * frac), replace=False)
            b = rng.choice(n, int(n * frac), replace=False)
            overlap = np.intersect1d(a, b)
            if len(overlap) < k * 10:
                continue
            ga = GaussianMixture(k, covariance_type="diag", random_state=t,
                                 max_iter=200, reg_covar=1e-5).fit(X[a])
            gb = GaussianMixture(k, covariance_type="diag", random_state=t + 100,
                                 max_iter=200, reg_covar=1e-5).fit(X[b])
            aris.append(adjusted_rand_score(ga.predict(X[overlap]), gb.predict(X[overlap])))
        m, sd = np.mean(aris), np.std(aris, ddof=1) if len(aris) > 1 else 0.0
        se = sd / np.sqrt(len(aris)) if aris else 0.0
        rows.append({"K": k, "ARI_mean": m, "ARI_std": sd, "ARI_se": se, "n": len(aris)})
        print(f"  K={k:3d}  ARI={m:.4f}  SE={se:.4f}  (n={len(aris)})")
    return pd.DataFrame(rows)


def report_significance(curve: pd.DataFrame) -> int | None:
    """
    最良Kが2位以下と有意に区別できるかを確認する。
    標準誤差の2倍以内に他のKが並ぶなら、その差はノイズであり「最適K」を主張できない。
    """
    best = curve.loc[curve["ARI_mean"].idxmax()]
    thresh = best["ARI_mean"] - 2 * best["ARI_se"]
    tied = curve[curve["ARI_mean"] >= thresh]["K"].tolist()
    print(f"  最良 K={int(best['K'])} (ARI={best['ARI_mean']:.4f} ± {best['ARI_se']:.4f})")
    if len(tied) > 1:
        print(f"  ※ 2SE以内に並ぶK: {tied} -> この範囲は区別できない")
        return None
    print(f"  -> K={int(best['K'])} は他と有意に区別できる")
    return int(best["K"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", default=["2018", "2026"])
    parser.add_argument("--k-values", nargs="+", type=int,
                         default=[8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 32])
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--out-dir", default="../output")
    args = parser.parse_args()

    results = {}
    for yr in args.years:
        print(f"\n=== {yr}年 ===")
        X, n_ab, n_uniq = build_unique_embeddings(f"../data/at_bat_sequences_{yr}.parquet")
        print(f"打席 {n_ab:,} -> ユニーク配列 {n_uniq:,} (埋め込み {X.shape})")
        curve = stability_curve(X, args.k_values, args.n_trials)
        best = report_significance(curve)
        curve.to_csv(f"{args.out_dir}/stability_{yr}.csv", index=False)
        results[yr] = (curve, best)

    print("\n=== 年度間比較 ===")
    merged = None
    for yr, (curve, best) in results.items():
        c = curve[["K", "ARI_mean", "ARI_se"]].rename(
            columns={"ARI_mean": f"ARI_{yr}", "ARI_se": f"SE_{yr}"})
        merged = c if merged is None else merged.merge(c, on="K")
    print(merged.round(4).to_string(index=False))

    # 年度間で「どちらのKが安定か」の傾向を見る(個別のKが有意でなくても方向性は読める)
    if len(results) == 2:
        y1, y2 = args.years
        d = merged[f"ARI_{y2}"] - merged[f"ARI_{y1}"]
        lo = merged[merged["K"] <= 18]
        hi = merged[merged["K"] >= 22]
        print(f"\n  低K域(<=18)の平均ARI: {y1}={lo[f'ARI_{y1}'].mean():.4f}  {y2}={lo[f'ARI_{y2}'].mean():.4f}")
        print(f"  高K域(>=22)の平均ARI: {y1}={hi[f'ARI_{y1}'].mean():.4f}  {y2}={hi[f'ARI_{y2}'].mean():.4f}")
        print(f"  -> {y2}年は高K域で相対的に安定" if
              (hi[f'ARI_{y2}'].mean() - lo[f'ARI_{y2}'].mean()) >
              (hi[f'ARI_{y1}'].mean() - lo[f'ARI_{y1}'].mean())
              else f"  -> 年度間で高K域の優位性に差はない")

    print()
    for yr, (curve, best) in results.items():
        print(f"  {yr}年: {'K=' + str(best) if best else '有意な最適Kなし'}")
    print("\n  ARIの絶対値が全体に低い(<0.6)場合、どのKでもクラスタは安定しておらず、")
    print("  安定性基準そのものがこのデータでは判定力を持たないと解釈すべき。")


if __name__ == "__main__":
    main()
