"""
投手ごと(または任意のシーケンス群)の有向グラフを集計し、
グラフ理論のsink概念から「セットアップ球」「ノックアウト球」を検出する。
論文 Section 3.1.2 の再現。
"""
import argparse
import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sgt import SGT

sys.stdout.reconfigure(encoding="utf-8")  # Windowsのcp932コンソールでも投手名(José等)を表示できるようにする


def aggregate_forward_dependency(sequences: pd.Series, alphabet: list[str], kappa: float = 1.0) -> pd.DataFrame:
    """複数シーケンスのSGT行列(u->vの前方依存度)を平均し、1つの有向グラフ行列にする"""
    sgt = SGT(alphabets=alphabet, kappa=kappa, lengthsensitive=False, flatten=False)
    mats = [sgt.fit(seq).values for seq in sequences]
    return pd.DataFrame(np.mean(mats, axis=0), index=alphabet, columns=alphabet)


def find_setup_and_knockout(matrix: pd.DataFrame, freq: pd.Series,
                             freq_threshold: float = 0.03, asym_threshold: float = 0.15):
    """
    matrix[u][v] = u の後に v が来る強さ(前方依存度)

    各球種vについて、流入(他球種の後に来る強さ)と流出(その後に他球種が来る強さ)の
    非対称度を計算する:
        asymmetry(v) = (inflow - outflow) / (inflow + outflow)   ∈ [-1, 1]

    +1に近い = 他の球の後に来るが、そこから次に繋がらない = ノックアウト球(sink)
     0付近    = 前後どちらにも万遍なく使われる               = セットアップ球

    生の差分(inflow - outflow)ではなく比率にすることで、投球数や球種頻度の
    スケールに依存せず、投手間で直接比較できる指標になる。
    """
    pitches = [p for p in matrix.index if freq.get(p, 0) >= freq_threshold]
    rows = {}
    for v in pitches:
        inflow = sum(matrix.loc[u, v] for u in pitches if u != v)
        outflow = sum(matrix.loc[v, u] for u in pitches if u != v)
        total = inflow + outflow
        rows[v] = (inflow - outflow) / total if total > 0 else 0.0

    asym = pd.Series(rows).sort_values(ascending=False)
    knockout = asym[asym > asym_threshold].index.tolist()
    setup = [p for p in pitches if p not in knockout]
    return setup, knockout, asym


def plot_pitcher_graph(matrix: pd.DataFrame, freq: pd.Series, title: str, out_path: str,
                        edge_threshold_pct: float = 0.6):
    """論文Figure 12/13相当: 有向グラフの可視化"""
    G = nx.DiGraph()
    for p in matrix.index:
        G.add_node(p, size=freq.get(p, 0))

    max_w = matrix.values.max() if matrix.values.max() > 0 else 1.0
    for u in matrix.index:
        for v in matrix.columns:
            w = matrix.loc[u, v]
            if u != v and w >= max_w * edge_threshold_pct:
                G.add_edge(u, v, weight=w)

    pos = nx.circular_layout(G)
    node_sizes = [3000 * G.nodes[n]["size"] + 300 for n in G.nodes]
    weights = [G[u][v]["weight"] / max_w * 4 for u, v in G.edges]

    plt.figure(figsize=(6, 6))
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color="#f4a259")
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6, edge_color="#c1121f",
                            connectionstyle="arc3,rad=0.15", arrowsize=15)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved graph -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-path", default="../data/at_bat_sequences.parquet")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--min-at-bats", type=int, default=40,
                         help="この打席数未満しかない投手は分析対象から除外")
    parser.add_argument("--asym-threshold", type=float, default=0.15,
                         help="この非対称度を超えた球種をノックアウト球と判定")
    parser.add_argument("--plot", action="store_true", help="投手ごとの有向グラフPNGを出力する")
    parser.add_argument("--out-dir", default="../output")
    args = parser.parse_args()

    df = pd.read_parquet(args.in_path)
    alphabet = sorted({p for seq in df["pitch_seq"] for p in seq})

    results = []
    for pitcher_id, group in df.groupby("pitcher"):
        if len(group) < args.min_at_bats:
            continue
        name = group["pitcher_name"].iloc[0] if "pitcher_name" in group else str(pitcher_id)

        freq = pd.Series([p for seq in group["pitch_seq"] for p in seq]).value_counts(normalize=True)
        matrix = aggregate_forward_dependency(group["pitch_seq"], alphabet, kappa=args.kappa)
        setup, knockout, asym = find_setup_and_knockout(matrix, freq, asym_threshold=args.asym_threshold)

        results.append({
            "pitcher": name,
            "n_at_bats": len(group),
            "n_pitch_types": int((freq >= 0.03).sum()),
            "setup_pitches": ", ".join(setup),
            "knockout_pitches": ", ".join(knockout) if knockout else "(なし・対称的)",
            "max_asymmetry": round(float(asym.max()), 3),
            "asymmetry": asym.round(3).to_dict(),
        })

        if args.plot:
            safe_name = name.replace(" ", "_")
            plot_pitcher_graph(matrix, freq, f"{name} (n={len(group)} at-bats)",
                                f"{args.out_dir}/graph_{safe_name}.png")

    result_df = pd.DataFrame(results).sort_values("max_asymmetry", ascending=False)
    cols = ["pitcher", "n_at_bats", "n_pitch_types", "setup_pitches", "knockout_pitches", "max_asymmetry"]

    print(f"\n=== 分析対象 {len(result_df)} 投手 ===")
    print("\n--- ノックアウト球が最も明確な投手 TOP15(定型に最も当てはまる) ---")
    print(result_df.head(15)[cols].to_string(index=False))

    result_df.to_json(f"{args.out_dir}/setup_knockout_summary.json", orient="records", force_ascii=False, indent=2)
    print(f"\nSaved summary -> {args.out_dir}/setup_knockout_summary.json")

    # 「速球+1-2変化球でフィニッシュ」の定型に当てはまらない投手
    print("\n=== ノックアウト球が検出されない投手(仮説の例外候補) ===")
    exceptions = result_df[result_df["knockout_pitches"] == "(なし・対称的)"]
    if exceptions.empty:
        print("  該当なし")
    else:
        print(f"  {len(exceptions)}/{len(result_df)} 投手 ({len(exceptions)/len(result_df)*100:.1f}%)\n")
        print(exceptions.sort_values("max_asymmetry")[cols].to_string(index=False))

    print("\n=== 非対称度の分布 ===")
    print(result_df["max_asymmetry"].describe().round(3).to_string())


if __name__ == "__main__":
    main()
