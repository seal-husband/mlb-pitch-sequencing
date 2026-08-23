"""
打席ごとの球種シーケンスをSGT(Sequence Graph Transform)で埋め込みベクトルに変換し、
ガウス混合モデル(GMM)でクラスタリングする。
論文 Section 2.2, 2.3 の再現。

SGT埋め込みは計算コストが高いためキャッシュする。クラスタリング設定(n_init, K範囲)を
変えて試すときは、キャッシュが再利用され埋め込みの再計算は走らない。
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from sgt import SGT
from sklearn.mixture import GaussianMixture

sys.stdout.reconfigure(encoding="utf-8")  # Windowsのcp932コンソールでも投手名(José等)を表示できるようにする

# 論文が報告している検証用の基準値(Section 3.1.1 / 3.2.1)
PAPER_N_CLUSTERS = 14
PAPER_HIGH_CONF_SHARE = 99.87  # 割当確率99%以上だった打席の割合(%)

# 希少球種は独立した次元を持つには出現数が少なすぎ、SGT埋め込みに分散ゼロの次元を大量に生む。
# GMMはそこに確率密度のスパイクを立てて尤度を発散させるため、BICに極小値が現れなくなる。
# 近い球種族へ統合してこれを防ぐ。(ST=スイーパーは7.5%あるので統合しない)
RARE_MERGE = {"SV": "SL", "CS": "CU"}  # スラーブ->スライダー, スローカーブ->カーブ
DROP_PITCHES = {"EP", "SC", "KN"}       # イーファス/スクリュー/ナックルは統合先がないので除去
# 統合後に残る中核9球種。年度をまたいで比較する際もこの語彙で揃える。
CORE_PITCHES = ["CH", "CU", "FC", "FF", "FS", "KC", "SI", "SL", "ST"]


def collapse_rare_pitches(sequences: pd.Series) -> pd.Series:
    """希少球種を統合/除去したシーケンスを返す"""
    def fix(seq):
        out = [RARE_MERGE.get(p, p) for p in seq if p not in DROP_PITCHES]
        return out
    return sequences.apply(fix)


def compute_alphabet(sequences: pd.Series) -> list[str]:
    """データセット全体に登場する球種を確定させる(埋め込み次元をそろえるため)"""
    return sorted({p for seq in sequences for p in seq})


def embed_sequences(sequences: pd.Series, alphabet: list[str], kappa: float = 1.0) -> pd.DataFrame:
    """各シーケンスをSGTベクトルに変換。論文2.2.2式(1)(2)と同じ定義を持つ公式SGT実装を使用。"""
    sgt = SGT(alphabets=alphabet, kappa=kappa, lengthsensitive=False, flatten=True)
    return pd.DataFrame([sgt.fit(seq) for seq in sequences]).reset_index(drop=True)


def load_or_build_embeddings(df: pd.DataFrame, alphabet: list[str], kappa: float,
                              cache_path: str | None) -> pd.DataFrame:
    if cache_path and os.path.exists(cache_path):
        X = pd.read_parquet(cache_path)
        if len(X) == len(df):
            print(f"Loaded cached embeddings <- {cache_path}")
            return X
        print(f"Cache size mismatch ({len(X)} != {len(df)}), recomputing...")

    print("Computing SGT embeddings...")
    X = embed_sequences(df["pitch_seq"], alphabet, kappa=kappa)
    if cache_path:
        X.to_parquet(cache_path, index=False)
        print(f"Cached embeddings -> {cache_path}")
    return X


def report_embedding_sparsity(X: np.ndarray) -> None:
    """
    分散が厳密にゼロの次元があると、GMMはその一点に確率密度のスパイクを立てて
    尤度を発散させる。結果としてコンポーネントを増やすほどBICが下がり続け、
    K選択が機能しなくなる。事前に縮退の程度を確認する。
    """
    var = X.var(axis=0)
    dead = int((var == 0).sum())
    print(f"\n--- 埋め込みの縮退チェック ---")
    print(f"  ゼロの割合: {(X == 0).mean()*100:.2f}%")
    print(f"  1打席あたり非ゼロ特徴量: {(X != 0).sum(1).mean():.1f} / {X.shape[1]}")
    print(f"  分散が厳密にゼロの次元: {dead} / {X.shape[1]}")
    print("  -> 縮退次元なし。BICによるK選択が機能する見込み" if dead == 0
          else f"  -> 縮退次元が{dead}個あり、GMMの尤度が発散しK選択が破綻する恐れ")


def select_k_by_bic(X: np.ndarray, k_range: range, n_init: int, cov_type: str = "diag", seed: int = 0):
    """BIC最小となるクラスタ数Kを選択(論文2.3)"""
    rows = []
    for k in k_range:
        gmm = GaussianMixture(n_components=k, covariance_type=cov_type,
                              random_state=seed, max_iter=200, n_init=n_init, reg_covar=1e-5)
        gmm.fit(X)
        rows.append({"K": k, "BIC": gmm.bic(X), "converged": gmm.converged_})
        print(f"  K={k:2d}  BIC={rows[-1]['BIC']:,.1f}  converged={rows[-1]['converged']}")

    curve = pd.DataFrame(rows)
    best_k = int(curve.loc[curve["BIC"].idxmin(), "K"])
    return best_k, curve


def report_bic_stability(curve: pd.DataFrame) -> None:
    """
    BIC曲線がKに対して単調に下がっているかを確認する。
    局所解に落ちた回があると、Kを増やしたのにBICが悪化する「逆行」が現れる。
    逆行が多いほどK選択は信用できない。
    """
    diffs = curve["BIC"].diff().dropna()
    regressions = (diffs > 0).sum()
    print(f"\n--- BIC曲線の安定性 ---")
    print(f"  Kを増やしてBICが悪化した回数: {regressions}/{len(diffs)}")
    if regressions:
        worst = diffs.max()
        print(f"  最大の逆行幅: {worst:,.0f}")
        bad_ks = curve['K'].iloc[1:][diffs > 0].tolist()
        print(f"  逆行が起きたK: {bad_ks}")
    print("  -> 逆行が0に近いほどK選択は信頼できる" if regressions <= 1
          else "  -> 逆行が多く、局所解の影響が残っている可能性が高い")


def report_assignment_confidence(probs: np.ndarray) -> None:
    """論文は「打席の99.87%が割当確率99%以上」と報告している。同じ指標で比較する。"""
    max_p = probs.max(axis=1)
    share = (max_p >= 0.99).mean() * 100
    print(f"\n--- クラスタ割当の確信度(論文 Section 3.1.1 との比較) ---")
    print(f"  割当確率99%以上の打席: {share:.2f}%   (論文: {PAPER_HIGH_CONF_SHARE}%)")
    low = max_p[max_p < 0.99]
    if len(low):
        print(f"  99%未満の打席: {len(low):,}件 / 平均割当確率 {low.mean()*100:.2f}% / 最小 {low.min()*100:.2f}%")
    print("  -> 論文同様、大半の打席が単一クラスタに強く対応している" if share >= 99
          else "  -> 論文より確信度が低く、クラスタの分離が甘い")


def summarize_clusters(df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """各クラスタの上位球種頻度を出す(論文Table 1相当)"""
    rows = []
    for cluster_id, group in df.groupby("pitch_cluster"):
        counts = pd.Series([p for seq in group["pitch_seq"] for p in seq]).value_counts(normalize=True)
        row = {"cluster": cluster_id, "n_at_bats": len(group)}
        for i, (pitch, freq) in enumerate(counts.head(top_n).items(), start=1):
            row[f"pitch_{i}"] = pitch
            row[f"freq_{i}"] = round(freq, 3)
        # 論文は全クラスタが速球系と変化球の両方を含むと報告している
        FB = {"FF", "SI", "FC", "FT"}
        row["has_fastball"] = any(p in FB for p in counts.index[:5])
        row["has_offspeed"] = any(p not in FB for p in counts.index[:5])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cluster")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-path", default="../data/at_bat_sequences.parquet")
    parser.add_argument("--out-path", default="../data/clustered_sequences.parquet")
    parser.add_argument("--cache-path", default=None,
                         help="SGT埋め込みのキャッシュ先。指定すると2回目以降は再計算しない")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--k-min", type=int, default=6)
    parser.add_argument("--k-max", type=int, default=24,
                         help="論文は球種14クラスタ・ゾーン9クラスタを得ている")
    parser.add_argument("--n-init", type=int, default=1,
                         help="GMMのランダム初期値の試行回数。上げると局所解の影響が減る(計算時間は比例)")
    parser.add_argument("--covariance-type", default="diag", choices=["diag", "full", "tied", "spherical"],
                         help="共分散の型。パラメータ数が変わりBICの罰則項に直結する("
                              "144次元で diag=288/成分, full=10584/成分)")
    parser.add_argument("--collapse-rare", action="store_true",
                         help="希少球種(SV/CS/EP)を統合し、分散ゼロの次元を減らす")
    parser.add_argument("--force-k", type=int, default=None,
                         help="BIC探索を行わずKを固定する。BICはこの埋め込みに対し極小値を持たない"
                              "(K=200まで単調減少)ため、論文のK=14で再現する場合はこれを使う")
    parser.add_argument("--bic-curve-out", default=None, help="BIC曲線のCSV出力先")
    args = parser.parse_args()

    df = pd.read_parquet(args.in_path)
    print(f"Loaded {len(df):,} at-bat sequences")

    if args.collapse_rare:
        before = len(compute_alphabet(df["pitch_seq"]))
        df = df.copy()
        df["pitch_seq"] = collapse_rare_pitches(df["pitch_seq"])
        df = df[df["pitch_seq"].apply(len) >= 2]  # 除去で1球以下になった打席は落とす
        after = len(compute_alphabet(df["pitch_seq"]))
        print(f"希少球種を統合: {before} -> {after} 球種 "
              f"({before**2} -> {after**2} 次元), 残り {len(df):,} 打席")

    alphabet = compute_alphabet(df["pitch_seq"])
    print(f"Alphabet ({len(alphabet)} pitch types): {alphabet}")

    X = load_or_build_embeddings(df, alphabet, args.kappa, args.cache_path)
    X_values = X.fillna(0).values
    report_embedding_sparsity(X_values)

    if args.force_k:
        best_k = args.force_k
        print(f"\nK={best_k} に固定 (BIC探索をスキップ)   (論文: {PAPER_N_CLUSTERS})")
    else:
        print(f"\nSelecting K via BIC (n_init={args.n_init}, covariance={args.covariance_type})...")
        best_k, curve = select_k_by_bic(X_values, range(args.k_min, args.k_max + 1),
                                        args.n_init, args.covariance_type)
        print(f"\nBest K = {best_k}   (論文: {PAPER_N_CLUSTERS})")
        report_bic_stability(curve)

        if args.bic_curve_out:
            curve.to_csv(args.bic_curve_out, index=False)
            print(f"  BIC曲線を保存 -> {args.bic_curve_out}")

    gmm = GaussianMixture(n_components=best_k, covariance_type=args.covariance_type,
                          random_state=0, max_iter=200, n_init=args.n_init, reg_covar=1e-5)
    labels = gmm.fit_predict(X_values)
    probs = gmm.predict_proba(X_values)
    report_assignment_confidence(probs)

    df = df.reset_index(drop=True)
    df["pitch_cluster"] = labels
    df["cluster_prob"] = probs.max(axis=1)

    summary = summarize_clusters(df)
    print("\n--- クラスタ構成(論文 Table 1相当) ---")
    print(summary.to_string(index=False))
    both = (summary["has_fastball"] & summary["has_offspeed"]).sum()
    print(f"\n  速球系と変化球の両方を含むクラスタ: {both}/{len(summary)}"
          f"   (論文: 全クラスタが該当)")

    df.to_parquet(args.out_path, index=False)
    print(f"\nSaved clustered sequences -> {args.out_path}")


if __name__ == "__main__":
    main()
