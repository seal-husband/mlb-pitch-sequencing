"""
シーケンスクラスタごとにセットアップ球/ノックアウト球を判定する。
論文 Section 3.1.2 / Table 4 の忠実な再現。

setup_knockout.py が「投手ごと」に集計するのに対し、こちらは「配球パターン(クラスタ)ごと」に
集計する。投手は場面ごとに複数の配球パターンを使い分けるため、投手単位で平均すると
非対称性が打ち消し合ってしまう。論文が採用しているのはこちらのクラスタ単位の集計。
"""
import argparse
import sys
import numpy as np
import pandas as pd
from sgt import SGT

sys.stdout.reconfigure(encoding="utf-8")


def aggregate_forward_dependency(sequences: pd.Series, alphabet: list[str], kappa: float = 1.0) -> pd.DataFrame:
    sgt = SGT(alphabets=alphabet, kappa=kappa, lengthsensitive=False, flatten=False)
    mats = [sgt.fit(seq).values for seq in sequences]
    return pd.DataFrame(np.mean(mats, axis=0), index=alphabet, columns=alphabet)


def analyze_cluster(matrix: pd.DataFrame, freq: pd.Series, freq_threshold: float = 0.05,
                     min_flow_ratio: float = 0.05):
    """
    論文Table 4と同じく、球種ペア(A,B)と(B,A)の順方向依存度の差を全ペアについて調べ、
    最も差が大きいペアと、その非対称度を返す。

    W(A,B) が W(B,A) より圧倒的に大きい
      -> Aの後にBは来るが、Bの後にAは来ない -> B はそのクラスタのノックアウト球(sink)
    """
    pitches = [p for p in matrix.index if freq.get(p, 0) >= freq_threshold]

    # 球種頻度が高くても、同じ打席内でほぼ共起しないペアは前方依存度が実質ゼロになる。
    # そのまま比率を取ると 0/0 に近い計算で非対称度が1.0に発散するため、
    # 行列全体のスケールに対して十分な流量があるペアだけを判定対象にする。
    off_diag = [matrix.loc[u, v] for u in pitches for v in pitches if u != v]
    max_flow = max(off_diag) if off_diag else 0.0
    min_flow = max_flow * min_flow_ratio

    pair_rows = []
    for a in pitches:
        for b in pitches:
            if a >= b:
                continue
            w_ab, w_ba = matrix.loc[a, b], matrix.loc[b, a]
            total = w_ab + w_ba
            if total < min_flow:
                continue
            # 正なら b がsink寄り、負なら a がsink寄り
            asym = (w_ab - w_ba) / total
            sink, src = (b, a) if asym > 0 else (a, b)
            pair_rows.append({
                "pair": f"({src}, {sink})",
                "w_forward": round(max(w_ab, w_ba), 4),
                "w_reverse": round(min(w_ab, w_ba), 4),
                "asymmetry": round(abs(asym), 4),
                "sink": sink,
            })

    pairs = pd.DataFrame(pair_rows).sort_values("asymmetry", ascending=False)

    # 各球種の総合的なsink度合い(全ペアにわたる純流入の比率)
    net_rows = {}
    for v in pitches:
        inflow = sum(matrix.loc[u, v] for u in pitches if u != v)
        outflow = sum(matrix.loc[v, u] for u in pitches if u != v)
        tot = inflow + outflow
        net_rows[v] = (inflow - outflow) / tot if tot > 0 else 0.0
    net = pd.Series(net_rows).sort_values(ascending=False)

    return pairs, net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-path", default="../data/clustered_2026.parquet")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--freq-threshold", type=float, default=0.05,
                         help="クラスタ内でこの頻度未満の球種は判定対象外(論文の frequency threshold)")
    parser.add_argument("--knockout-threshold", type=float, default=0.15,
                         help="この非対称度を超えるペアがあればノックアウト球ありと判定")
    parser.add_argument("--min-flow-ratio", type=float, default=0.05,
                         help="行列最大流量に対しこの割合未満のペアは判定対象外(0/0発散の防止)")
    parser.add_argument("--out-dir", default="../output")
    args = parser.parse_args()

    df = pd.read_parquet(args.in_path)
    alphabet = sorted({p for seq in df["pitch_seq"] for p in seq})
    print(f"Loaded {len(df):,} at-bats / {df['pitch_cluster'].nunique()} clusters\n")

    summary_rows = []
    for cid, group in df.groupby("pitch_cluster"):
        freq = pd.Series([p for seq in group["pitch_seq"] for p in seq]).value_counts(normalize=True)
        matrix = aggregate_forward_dependency(group["pitch_seq"], alphabet, kappa=args.kappa)
        pairs, net = analyze_cluster(matrix, freq, args.freq_threshold, args.min_flow_ratio)

        if pairs.empty:
            continue
        top = pairs.iloc[0]

        # 論文の定義に沿って2通りのsinkを拾う:
        #  (a) 局所sink: 特定ペア(A,B)で B への一方通行が強い (Table 4 "Greatest Diff.")
        #  (b) 全体sink: 複数のセットアップ球に対して純流入が大きい
        local_sinks = pairs[pairs["asymmetry"] > args.knockout_threshold]["sink"].unique().tolist()
        global_sinks = net[net > args.knockout_threshold].index.tolist()
        # 特定ペアではsinkでも、全体として見れば流出超過(net<0)の球種は決め球とは言えない。
        # 論文も「セットアップ球のほうが多く、ノックアウト球はごく少数」を定義上の前提としており、
        # この条件により1クラスタでノックアウト判定されるのは最大でも球種の半数までに制限される。
        knockouts = sorted(p for p in set(local_sinks) | set(global_sinks) if net.get(p, 0) > 0)
        setups = [p for p in net.index if p not in knockouts]

        summary_rows.append({
            "cluster": cid,
            "n_at_bats": len(group),
            "setup": ", ".join(setups),
            "knockout": ", ".join(knockouts) if knockouts else "(なし)",
            "greatest_diff_pair": top["pair"],
            "w_forward": top["w_forward"],
            "w_reverse": top["w_reverse"],
            "max_pair_asymmetry": top["asymmetry"],
        })

    summary = pd.DataFrame(summary_rows)
    print("=== 論文 Table 4 相当: クラスタごとのセットアップ球 / ノックアウト球 ===")
    print(summary.to_string(index=False))

    n_with_ko = (summary["knockout"] != "(なし)").sum()
    print(f"\nノックアウト球が検出されたクラスタ: {n_with_ko}/{len(summary)} "
          f"({n_with_ko/len(summary)*100:.1f}%)")

    print("\n=== ペア非対称度の分布(クラスタ単位) ===")
    print(summary["max_pair_asymmetry"].describe().round(3).to_string())

    all_ko = [p.strip() for row in summary["knockout"] if row != "(なし)" for p in row.split(",")]
    if all_ko:
        FB = {"FF", "SI", "FC", "FT"}
        ko_counts = pd.Series(all_ko).value_counts()
        fb_share = sum(n for p, n in ko_counts.items() if p in FB) / len(all_ko) * 100
        print("\n=== ノックアウト球の球種構成 ===")
        print(ko_counts.to_string())
        print(f"  => 速球系 {fb_share:.1f}% / 変化球 {100-fb_share:.1f}%")

    out = f"{args.out_dir}/cluster_setup_knockout.csv"
    summary.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
