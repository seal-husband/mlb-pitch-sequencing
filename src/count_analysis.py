"""
「変化球でカウントを整え、高速化した速球を決め球にする」という仮説を検定する。

これまでの分析は打席内の順序(どの球の後にどの球が来るか)を見てきたが、
この仮説はカウント状況に関する主張なので別の測り方が要る。

検定する3つの予測:
  (1) 速球は高速化しているか
  (2) 速球比率の低下は早いカウントに集中し、2ストライク後は維持/上昇しているか
  (3) 三振を奪った最後の1球に占める速球の割合が上昇しているか  ← 最も直接的

(3)が「決め球としての速球」を直接測る。
"""
import argparse
import sys
import numpy as np
import pandas as pd
import pybaseball
from pybaseball import statcast

sys.stdout.reconfigure(encoding="utf-8")
pybaseball.cache.enable()

FB = {"FF", "SI", "FC"}
DROP = {"PO", "IN", "AB", "UN", "FA", "EP", "SC", "KN", ""}


def count_bucket(balls, strikes):
    if balls == 0 and strikes == 0:
        return "初球"
    if strikes == 2:
        return "2ストライク"
    if strikes > balls:
        return "追い込み途中"
    if balls > strikes:
        return "ボール先行"
    return "平行カウント"


def year_stats(year: str, start: str, end: str) -> dict:
    df = statcast(start_dt=start, end_dt=end)
    df = df.dropna(subset=["pitch_type", "balls", "strikes"])
    df = df[~df["pitch_type"].isin(DROP)]
    df["is_fb"] = df["pitch_type"].isin(FB)
    df["is_ff"] = df["pitch_type"] == "FF"
    df["bucket"] = [count_bucket(b, s) for b, s in zip(df["balls"], df["strikes"])]

    out = {"年": year, "総球数": len(df)}
    # (1) 球速
    ff = df[df["is_ff"]]
    out["FF平均球速"] = round(ff["release_speed"].mean(), 2)
    out["FF95%点球速"] = round(ff["release_speed"].quantile(0.95), 2)
    # (2) カウント別の速球比率
    for b, g in df.groupby("bucket"):
        out[f"速球%_{b}"] = round(g["is_fb"].mean() * 100, 2)
        out[f"FF%_{b}"] = round(g["is_ff"].mean() * 100, 2)
    # (3) 三振を取った最後の1球
    k = df[df["events"] == "strikeout"]
    out["三振数"] = len(k)
    out["決め球が速球%"] = round(k["is_fb"].mean() * 100, 2)
    out["決め球がFF%"] = round(k["is_ff"].mean() * 100, 2)
    # 参考: 空振り三振に限定
    ks = k[k["description"].isin(["swinging_strike", "swinging_strike_blocked"])]
    out["空振り三振数"] = len(ks)
    out["空振り決め球が速球%"] = round(ks["is_fb"].mean() * 100, 2) if len(ks) else np.nan
    out["空振り決め球がFF%"] = round(ks["is_ff"].mean() * 100, 2) if len(ks) else np.nan
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+",
                         default=["2018", "2019", "2021", "2022", "2023", "2024", "2025", "2026"])
    parser.add_argument("--out", default="../output/count_analysis.csv")
    args = parser.parse_args()

    rows = []
    for y in args.years:
        print(f"  {y} 取得中...")
        rows.append(year_stats(y, f"{y}-03-25", f"{y}-08-22"))
        print(f"    完了 ({rows[-1]['総球数']:,}球)")

    t = pd.DataFrame(rows).set_index("年")
    t.to_csv(args.out, encoding="utf-8-sig")

    from scipy import stats as st
    yi = [int(y) for y in t.index]

    def show(title, cols):
        print(f"\n=== {title} ===")
        print(t[cols].to_string())
        for c in cols:
            v = t[c].astype(float).values
            r = st.spearmanr(yi, v)
            mark = "★" if r.pvalue < 0.05 else " "
            print(f" {mark} {c:22s} rho={r.statistic:+.3f} p={r.pvalue:.4f}  "
                  f"{v[0]:.2f} -> {v[-1]:.2f} ({v[-1]-v[0]:+.2f})")

    show("(1) 速球の高速化", ["FF平均球速", "FF95%点球速"])
    buckets = ["初球", "ボール先行", "平行カウント", "追い込み途中", "2ストライク"]
    show("(2) カウント別のFF比率", [f"FF%_{b}" for b in buckets if f"FF%_{b}" in t.columns])
    show("(2b) カウント別の速球系比率", [f"速球%_{b}" for b in buckets if f"速球%_{b}" in t.columns])
    show("(3) 三振の決め球", ["決め球が速球%", "決め球がFF%", "空振り決め球が速球%", "空振り決め球がFF%"])

    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
