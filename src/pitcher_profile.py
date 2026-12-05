"""
個別投手の配球プロファイルを作る。論文 Figure 10-13 相当。

出力:
  - 配球ネットワーク図(論文 Fig 12/13相当): ノード=球種(大きさ=使用率)、
    エッジ=前方依存度(太さ=強さ、向き=どちらが先か)
  - セットアップ球/ノックアウト球の判定
  - 対左打者/対右打者の比較(論文 Fig 10/11相当)

複数年を合算できる(--years 2018 2019)ので、論文の対象期間と2026年を同じ形式で比較できる。
"""
import argparse
import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sgt import SGT

# 日本語が豆腐(□)になるのを防ぐ。利用可能な日本語フォントを探して設定する。
# Windows → macOS → Linux の順に、最初に見つかったものを使う
for _f in ["Yu Gothic", "MS Gothic", "Meiryo", "Hiragino Sans", "Hiragino Kaku Gothic ProN",
           "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "TakaoGothic"]:
    if any(_f == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
else:
    print("[warn] 日本語フォントが見つからない。図の日本語が□になる"
          "(Linux なら fonts-noto-cjk か fonts-ipafont-gothic を入れる)", file=sys.stderr)
plt.rcParams["axes.unicode_minus"] = False

sys.stdout.reconfigure(encoding="utf-8")

from build_features import collapse_rare_pitches, CORE_PITCHES
from setup_knockout import find_setup_and_knockout

FB = {"FF", "SI", "FC"}
FB_COLOR, OS_COLOR = "#F2C14E", "#E4572E"


def load_pitcher(years, name_query: str, merge_st: bool = False):
    frames = []
    for y in years:
        d = pd.read_parquet(f"../data/at_bat_sequences_{y}.parquet")
        d["nm"] = d["pitcher_name"].str.title()
        d = d[d["nm"].str.contains(name_query, case=False, na=False)]
        if len(d):
            d = d.assign(year=y)
            frames.append(d)
    if not frames:
        return None, None
    df = pd.concat(frames, ignore_index=True)
    seqs = collapse_rare_pitches(df["pitch_seq"])
    vocab = list(CORE_PITCHES)
    if merge_st:
        seqs = seqs.apply(lambda x: ["SL" if p == "ST" else p for p in x])
        vocab = [p for p in vocab if p != "ST"]
    seqs = seqs.apply(lambda x: [p for p in x if p in vocab])
    df = df.assign(seq=seqs)
    return df[df["seq"].apply(len) >= 2], vocab


def dependency_matrix(seqs: pd.Series, vocab: list, kappa: float = 1.0) -> pd.DataFrame:
    """同一配列は同一行列になるので、ユニーク配列だけ計算して出現回数で加重平均"""
    keys = seqs.apply(lambda s: "-".join(s))
    counts = keys.value_counts()
    sgt = SGT(alphabets=list(vocab), kappa=kappa, lengthsensitive=False, flatten=False)
    total = np.zeros((len(vocab), len(vocab)))
    for key, c in counts.items():
        total += sgt.fit(key.split("-")).values * c
    return pd.DataFrame(total / counts.sum(), index=vocab, columns=vocab)


def draw_network(M: pd.DataFrame, freq: pd.Series, title: str, out_path: str,
                  freq_min: float = 0.03, edge_keep: float = 0.35):
    """
    論文Fig 12/13相当。使用率freq_min以上の球種のみ描画し、
    各ペアは強いほうの向きだけを矢印で描く(双方向の矢印は可読性を落とすため)。
    """
    pitches = [p for p in M.index if freq.get(p, 0) >= freq_min]
    if len(pitches) < 2:
        print(f"  (球種が少なすぎて描画できません: {pitches})")
        return

    sub = M.loc[pitches, pitches]
    off = [sub.loc[u, v] for u in pitches for v in pitches if u != v]
    mx = max(off) if off else 1.0

    G = nx.DiGraph()
    for p in pitches:
        G.add_node(p, size=freq.get(p, 0))
    for i, a in enumerate(pitches):
        for b in pitches[i + 1:]:
            w_ab, w_ba = sub.loc[a, b], sub.loc[b, a]
            src, dst, w = (a, b, w_ab) if w_ab >= w_ba else (b, a, w_ba)
            if w >= mx * edge_keep:
                # 非対称度が高いほど一方通行=決め球への流れが強い
                asym = abs(w_ab - w_ba) / (w_ab + w_ba) if (w_ab + w_ba) > 0 else 0
                G.add_edge(src, dst, weight=w, asym=asym)

    pos = nx.circular_layout(G)
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    sizes = [900 + 9000 * G.nodes[n]["size"] for n in G.nodes]
    colors = [FB_COLOR if n in FB else OS_COLOR for n in G.nodes]
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors,
                            edgecolors="#333", linewidths=1.4, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight="bold", ax=ax)

    for u, v, d in G.edges(data=True):
        ax.annotate("", xy=pos[v], xytext=pos[u],
                    arrowprops=dict(arrowstyle="-|>",
                                    linewidth=0.8 + 5.0 * d["weight"] / mx,
                                    color=plt.cm.Reds(0.35 + 0.6 * min(d["asym"] / 0.4, 1)),
                                    alpha=0.85, shrinkA=26, shrinkB=26,
                                    connectionstyle="arc3,rad=0.13"))

    lab = {p: f"{freq.get(p,0)*100:.0f}%" for p in G.nodes}
    nx.draw_networkx_labels(G, {k: (x, y - 0.19) for k, (x, y) in pos.items()},
                             labels=lab, font_size=9, font_color="#555", ax=ax)
    ax.set_title(title, fontsize=13, pad=14)
    ax.axis("off")
    # ノードが図の端で切れないよう余白を確保する(円形レイアウトは半径1なので少し広げる)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.42, 1.3)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", markersize=11,
                              markerfacecolor=FB_COLOR, markeredgecolor="#333", label="速球系"),
                       Line2D([], [], marker="o", ls="", markersize=11,
                              markerfacecolor=OS_COLOR, markeredgecolor="#333", label="変化球")],
              loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor="white")
    plt.close()
    print(f"  -> {out_path}")


def profile(df: pd.DataFrame, vocab: list, label: str, out_dir: str, slug: str):
    freq = pd.Series([p for s in df["seq"] for p in s]).value_counts(normalize=True)
    M = dependency_matrix(df["seq"], vocab)
    setup, knockout, asym = find_setup_and_knockout(M, freq, asym_threshold=0.15)

    print(f"\n{'='*62}\n{label}   {len(df):,}打席")
    print(f"  球種構成: " + "  ".join(f"{k} {v*100:.1f}%" for k, v in freq[freq >= 0.03].items()))
    print(f"  セットアップ球: {', '.join(setup) if setup else '(なし)'}")
    print(f"  ノックアウト球: {', '.join(knockout) if knockout else '(検出されず・対称的)'}")
    print(f"  非対称度(sink度合い): " +
          "  ".join(f"{k}:{v:+.3f}" for k, v in asym.sort_values(ascending=False).items()))
    draw_network(M, freq, f"{label}  (n={len(df):,})", f"{out_dir}/net_{slug}.png")

    # 対左/対右
    splits = {}
    for stand, tag in [("L", "対左打者"), ("R", "対右打者")]:
        g = df[df["stand"] == stand]
        if len(g) < 60:
            continue
        f2 = pd.Series([p for s in g["seq"] for p in s]).value_counts(normalize=True)
        M2 = dependency_matrix(g["seq"], vocab)
        s2, k2, _ = find_setup_and_knockout(M2, f2, asym_threshold=0.15)
        splits[stand] = (f2, M2)
        print(f"  [{tag}] {len(g):,}打席  " +
              "  ".join(f"{k} {v*100:.0f}%" for k, v in f2[f2 >= 0.05].items()) +
              f"   ノックアウト: {', '.join(k2) if k2 else '(なし)'}")
        draw_network(M2, f2, f"{label} {tag} (n={len(g):,})", f"{out_dir}/net_{slug}_{stand}.png")

    if "L" in splits and "R" in splits:
        fl, Ml = splits["L"]
        fr, Mr = splits["R"]
        print(f"  ── 左右の使い分け ──")
        print(f"     球種構成の乖離(JS距離): {js_divergence(fl, fr, vocab):.4f}")
        print(f"     配球順序の乖離(相関):   {matrix_corr(Ml, Mr):.4f}")
    return freq, M


def js_divergence(p: pd.Series, q: pd.Series, vocab: list) -> float:
    """
    対左と対右の球種構成がどれだけ違うかをJensen-Shannon距離で測る。
    0=完全に同じ、1=完全に別物。左右で球種を入れ替える投手ほど大きくなる。
    """
    a = np.array([p.get(k, 0.0) for k in vocab], dtype=float)
    b = np.array([q.get(k, 0.0) for k in vocab], dtype=float)
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2

    def kl(x, y):
        mask = x > 0
        return float((x[mask] * np.log2(x[mask] / y[mask])).sum())

    return float(np.sqrt(max(0.5 * kl(a, m) + 0.5 * kl(b, m), 0.0)))


def matrix_corr(A: pd.DataFrame, B: pd.DataFrame) -> float:
    """対左と対右で前方依存度の構造(順序の組み立て)がどれだけ似ているか"""
    a, b = A.values.flatten(), B.values.flatten()
    keep = (a > 0) | (b > 0)
    if keep.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[keep], b[keep])[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", required=True)
    parser.add_argument("--pitchers", nargs="+", required=True)
    parser.add_argument("--merge-st", action="store_true")
    parser.add_argument("--out-dir", default="../output/profiles")
    args = parser.parse_args()

    import os
    os.makedirs(args.out_dir, exist_ok=True)

    for q in args.pitchers:
        df, vocab = load_pitcher(args.years, q, args.merge_st)
        if df is None or df.empty:
            print(f"\n{q}: データが見つかりません")
            continue
        name = df["nm"].iloc[0]
        yrs = "+".join(sorted(df["year"].unique()))
        slug = name.replace(" ", "_").replace("í", "i").replace("á", "a").replace("é", "e")
        profile(df, vocab, f"{name}  [{yrs}]", args.out_dir, f"{slug}_{yrs}")


if __name__ == "__main__":
    main()
