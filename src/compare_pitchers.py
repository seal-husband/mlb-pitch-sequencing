"""
複数投手の配球ネットワークを対左打者/対右打者で並べた比較図を作る。

pitcher_profile.py の個別図と違い、全パネルで球種の位置を固定する。
さらに速球系を左半分、変化球を右半分に配置するので、
「左から右への矢印 = 速球で組み立てて変化球へ」が視覚的に読める。
位置が揃っているため投手間・左右間の構造差を直接見比べられる。
"""
import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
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

from pitcher_profile import load_pitcher, dependency_matrix

FB_ORDER = ["FF", "SI", "FC"]                    # 左半分
OS_ORDER = ["CU", "KC", "SL", "ST", "CH", "FS"]  # 右半分
FB_COLOR, OS_COLOR = "#F2C14E", "#E4572E"

# 球種ごとの固定座標。速球系は左、変化球は右に配置する。
POS = {}
for i, p in enumerate(FB_ORDER):
    ang = np.pi * (0.72 + 0.56 * i / max(len(FB_ORDER) - 1, 1))  # 130°〜230°
    POS[p] = (np.cos(ang), np.sin(ang))
for i, p in enumerate(OS_ORDER):
    ang = np.pi * (0.42 - 0.84 * i / max(len(OS_ORDER) - 1, 1))  # 75°〜-75°
    POS[p] = (np.cos(ang), np.sin(ang))


def panel(ax, M, freq, title, freq_min=0.03, edge_keep=0.35, asym_min=0.05):
    pitches = [p for p in POS if freq.get(p, 0) >= freq_min]
    if len(pitches) < 2:
        ax.text(0.5, 0.5, "データ不足", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return

    sub = M.loc[pitches, pitches]
    off = [sub.loc[u, v] for u in pitches for v in pitches if u != v]
    mx = max(off) if off else 1.0

    # エッジ(強いほうの向きだけを描く)
    for i, a in enumerate(pitches):
        for b in pitches[i + 1:]:
            w_ab, w_ba = sub.loc[a, b], sub.loc[b, a]
            src, dst, w = (a, b, w_ab) if w_ab >= w_ba else (b, a, w_ba)
            if w < mx * edge_keep:
                continue
            tot = w_ab + w_ba
            asym = abs(w_ab - w_ba) / tot if tot > 0 else 0
            # 両方向がほぼ互角のペアに矢印を描くと、ノイズ同然の差が
            # 「この順番で投げている」と誤読される。向きなしの線で示す。
            directed = asym >= asym_min
            ax.annotate("", xy=POS[dst], xytext=POS[src],
                        arrowprops=dict(arrowstyle="-|>" if directed else "-",
                                        linewidth=0.7 + 4.2 * w / mx,
                                        color=(plt.cm.Reds(0.32 + 0.62 * min(asym / 0.4, 1))
                                               if directed else "#9aa0a6"),
                                        alpha=0.85 if directed else 0.55,
                                        linestyle="-" if directed else (0, (4, 3)),
                                        shrinkA=20, shrinkB=20,
                                        connectionstyle="arc3,rad=0.14"))
    # ノード
    for p in pitches:
        x, y = POS[p]
        area = 380 + 3400 * freq.get(p, 0)
        ax.scatter([x], [y], s=area,
                   c=FB_COLOR if p in FB_ORDER else OS_COLOR,
                   edgecolors="#333", linewidths=1.2, zorder=3)
        # ノードが大きいときは使用率を内部に入れる。外に置くとノードに隠れるうえ、
        # 隠れない位置はパネルの縦横比に依存して不安定なため。
        if freq.get(p, 0) >= 0.18:
            ax.text(x, y + 0.075, p, ha="center", va="center", fontsize=9.5,
                    fontweight="bold", zorder=4)
            ax.text(x, y - 0.085, f"{freq.get(p,0)*100:.0f}%", ha="center", va="center",
                    fontsize=7.5, color="#4a3a10", zorder=4)
        else:
            ax.text(x, y, p, ha="center", va="center", fontsize=9.5,
                    fontweight="bold", zorder=4)
            ax.text(x, y - 0.235, f"{freq.get(p,0)*100:.0f}%", ha="center", va="center",
                    fontsize=7.5, color="#666", zorder=4)

    ax.set_title(title, fontsize=10.5, pad=6)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", nargs="+", required=True,
                         help='"年,年:投手名" 形式。例: "2018,2019:Kershaw" "2026:Yamamoto"')
    parser.add_argument("--merge-st", action="store_true")
    parser.add_argument("--out", default="../output/comparison.png")
    parser.add_argument("--title", default="配球ネットワーク比較")
    parser.add_argument("--row-height", type=float, default=4.0,
                         help="1投手あたりの高さ(インチ)。投手数が多いときは下げる")
    args = parser.parse_args()

    entries = []
    for spec in args.specs:
        years_s, name = spec.split(":")
        years = years_s.split(",")
        df, vocab = load_pitcher(years, name, args.merge_st)
        if df is None or df.empty:
            print(f"  {name}: データなし")
            continue
        entries.append((df["nm"].iloc[0], "+".join(years), df, vocab))
        print(f"  {df['nm'].iloc[0]} [{'+'.join(years)}]: {len(df):,}打席")

    n = len(entries)
    fig, axes = plt.subplots(n, 2, figsize=(9.6, args.row_height * n))
    if n == 1:
        axes = axes.reshape(1, 2)

    for r, (name, yrs, df, vocab) in enumerate(entries):
        for c, (stand, tag) in enumerate([("L", "対左打者"), ("R", "対右打者")]):
            g = df[df["stand"] == stand]
            if len(g) < 40:
                axes[r, c].axis("off")
                continue
            f = pd.Series([p for s in g["seq"] for p in s]).value_counts(normalize=True)
            M = dependency_matrix(g["seq"], vocab)
            panel(axes[r, c], M, f, f"{name} [{yrs}]  {tag}  n={len(g):,}")

    fig.legend(handles=[Line2D([], [], marker="o", ls="", markersize=10,
                               markerfacecolor=FB_COLOR, markeredgecolor="#333", label="速球系(左側)"),
                        Line2D([], [], marker="o", ls="", markersize=10,
                               markerfacecolor=OS_COLOR, markeredgecolor="#333", label="変化球(右側)"),
                        Line2D([], [], color="#c0392b", lw=2.4, label="→ 順序に方向性あり"),
                        Line2D([], [], color="#9aa0a6", lw=2.0, ls=(0, (4, 3)),
                               label="-- 順序が定まらない(前後がほぼ互角)")],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(args.title, fontsize=14, y=0.995)
    plt.tight_layout(rect=[0, 0.022, 1, 0.985])
    plt.savefig(args.out, dpi=150, facecolor="white")
    plt.close()
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
