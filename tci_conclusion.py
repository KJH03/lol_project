"""
TCI를 활용한 결론: 소환사의 실력을 객관적으로 설명할 수 있는가

[결론 1] 승률 vs TCI, 어느 쪽이 소환사 실력을 더 안정적으로 측정하는가 (반분 신뢰도)
  - 소환사별 경기를 시간순으로 앞 절반 / 뒤 절반으로 나눔
  - 앞 절반의 승률과 뒤 절반의 승률의 상관, 앞 절반의 평균 TCI와 뒤 절반의 평균 TCI의 상관을 비교
  - 실력을 측정하는 지표라면 같은 소환사는 앞/뒤에서 비슷한 값이 나와야 함 → 상관이 높을수록 좋은 지표

[결론 2] 승률만 보면 놓치는 소환사: 진 경기에서도 잘한 소환사
  - 패배한 경기 중 TCI > 0 (상대 라이너보다 잘한 경기)의 비율
  - 승률은 50% 미만이지만 평균 TCI는 상위 25%인 소환사 수 (= 팀 운이 나빴던 소환사)

입력 (모두 tci_model.py 실행 후 생성됨)
  - tci_dataset_{LANE}.csv           : matchId, side, puuid
  - results/tci_predictions_{LANE}.csv : matchId, side, win, TCI_pred
출력
  - results/conclusion_summary.csv   : 라인별 결과 수치
  - results/conclusion1_split_half.png
  - results/conclusion2_winrate_vs_tci.png

사용법:
  data_process.py, tci_model.py와 같은 폴더에 두고 실행
  python tci_conclusion.py
"""
import os
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LANES = ["TOP", "MIDDLE", "JUNGLE", "BOTTOM"]
MIN_GAMES = 20   # 앞/뒤 절반에 각각 10경기 이상이 되도록 20경기 이상 플레이한 소환사만 사용

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")

# 색상 (TCI = 파랑, 승률 = 주황)
C_TCI, C_WIN = "#257de0", "#f47230"
C_GRID, C_TEXT, C_SUB = "#e6e6e6", "#191919", "#666666"

# 한글 폰트
if platform.system() == "Windows":
    plt.rcParams["font.family"] = "Malgun Gothic"
elif platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


def match_order(match_id):
    """KR_7412345678 → 7412345678 (Riot matchId 숫자는 시간순으로 증가)"""
    try:
        return int(str(match_id).split("_")[-1])
    except ValueError:
        return 0


def load_lane(lane):
    ds = pd.read_csv(os.path.join(BASE_DIR, f"tci_dataset_{lane}.csv"), usecols=["matchId", "side", "puuid"])
    pr = pd.read_csv(os.path.join(RESULT_DIR, f"tci_predictions_{lane}.csv"))
    df = pr.merge(ds, on=["matchId", "side"], how="inner")
    df["order"] = df["matchId"].map(match_order)
    return df.rename(columns={"TCI_pred": "TCI"})


def spearman_brown(r):
    """반분 상관 → 전체 경기 기준 신뢰도로 보정"""
    return 2 * r / (1 + r) if r > -1 else np.nan


# ---------------------------------------------------------------------------
# 결론 1. 반분 신뢰도
# ---------------------------------------------------------------------------
def split_half(df):
    df = df[df.groupby("puuid")["matchId"].transform("size") >= MIN_GAMES].copy()
    df = df.sort_values(["puuid", "order"])
    df["rank"] = df.groupby("puuid").cumcount()
    df["n"] = df.groupby("puuid")["matchId"].transform("size")
    df["half"] = np.where(df["rank"] < df["n"] // 2, "first", "second")

    agg = df.groupby(["puuid", "half"]).agg(win=("win", "mean"), tci=("TCI", "mean")).unstack("half")
    r_win = agg["win"]["first"].corr(agg["win"]["second"])
    r_tci = agg["tci"]["first"].corr(agg["tci"]["second"])
    return {"n_players_split": len(agg), "r_win": r_win, "r_tci": r_tci,
            "rel_win": spearman_brown(r_win), "rel_tci": spearman_brown(r_tci)}, agg


# ---------------------------------------------------------------------------
# 결론 2. 진 경기에서도 잘한 소환사
# ---------------------------------------------------------------------------
def unlucky(df):
    lost = df[df["win"] == 0]
    good_in_loss = (lost["TCI"] > 0).mean()          # 패배 경기 중 상대보다 잘한 경기 비율
    bad_in_win = (df.loc[df["win"] == 1, "TCI"] < 0).mean()   # 승리 경기 중 상대보다 못한 경기 비율

    p = df[df.groupby("puuid")["matchId"].transform("size") >= MIN_GAMES]
    pl = p.groupby("puuid").agg(games=("win", "size"), winrate=("win", "mean"), tci=("TCI", "mean"))
    q75 = pl["tci"].quantile(0.75)
    unlucky_mask = (pl["winrate"] < 0.5) & (pl["tci"] >= q75)
    return {"lost_games_TCI_pos": good_in_loss, "won_games_TCI_neg": bad_in_win,
            "n_players": len(pl), "corr_winrate_tci": pl["winrate"].corr(pl["tci"]),
            "n_unlucky": int(unlucky_mask.sum()), "pct_unlucky": unlucky_mask.mean(),
            "tci_q75": q75}, pl, unlucky_mask


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------
def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(C_SUB)
    ax.tick_params(colors=C_SUB, labelsize=9)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_split_half(summary):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(summary))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, summary["r_win"], w, color=C_WIN, label="승률")
    b2 = ax.bar(x + w / 2 + 0.01, summary["r_tci"], w, color=C_TCI, label="평균 TCI")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, max(b.get_height(), 0) + 0.015,
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9, color=C_TEXT)
    ax.set_xticks(x, summary["lane"])
    ax.set_ylim(min(0, summary[["r_win", "r_tci"]].min().min() - 0.05), 1)
    ax.axhline(0, color=C_SUB, linewidth=0.8)
    ax.set_ylabel("앞 절반 vs 뒤 절반 상관계수", color=C_SUB)
    ax.set_title("같은 소환사의 앞 절반 경기와 뒤 절반 경기는 얼마나 비슷한가",
                 loc="left", fontsize=12, color=C_TEXT)
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout()
    path = os.path.join(RESULT_DIR, "conclusion1_split_half.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_winrate_vs_tci(players):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=False)
    for ax, lane in zip(axes, LANES):
        pl, mask, q75 = players[lane]
        ax.scatter(pl.loc[~mask, "winrate"] * 100, pl.loc[~mask, "tci"], s=10, color="#b5b5b5",
                   alpha=0.6, linewidths=0, label="그 외 소환사")
        ax.scatter(pl.loc[mask, "winrate"] * 100, pl.loc[mask, "tci"], s=14, color=C_TCI,
                   edgecolors="white", linewidths=0.5, label="승률 < 50%, TCI 상위 25%")
        ax.axvline(50, color=C_SUB, linewidth=0.8, linestyle="--")
        ax.axhline(q75, color=C_SUB, linewidth=0.8, linestyle=":")
        ax.set_title(f"{lane}  ({int(mask.sum())}명 / {len(pl)}명)", loc="left", fontsize=11, color=C_TEXT)
        ax.set_xlabel("승률 (%)", color=C_SUB)
        style(ax)
        ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    axes[0].set_ylabel("평균 TCI", color=C_SUB)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("승률은 낮지만 라인에서는 상대를 앞선 소환사", x=0.01, ha="left", fontsize=13, color=C_TEXT)
    fig.tight_layout()
    path = os.path.join(RESULT_DIR, "conclusion2_winrate_vs_tci.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    rows, players = [], {}
    for lane in LANES:
        df = load_lane(lane)
        r1, _ = split_half(df)
        r2, pl, mask = unlucky(df)
        players[lane] = (pl, mask, r2["tci_q75"])
        rows.append({"lane": lane, **r1, **r2})

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RESULT_DIR, "conclusion_summary.csv"), index=False)

    print("=" * 70)
    print(f"[결론 1] 반분 신뢰도 ({MIN_GAMES}경기 이상 소환사, 시간순 앞/뒤 절반)")
    print(summary[["lane", "n_players_split", "r_win", "r_tci", "rel_win", "rel_tci"]]
          .to_string(index=False, float_format="%.3f"))
    print("  r_* = 앞 절반과 뒤 절반의 상관, rel_* = 전체 경기 기준으로 보정한 신뢰도")

    print("\n[결론 2] 승률만 보면 놓치는 소환사")
    out = summary[["lane", "lost_games_TCI_pos", "won_games_TCI_neg", "corr_winrate_tci",
                   "n_unlucky", "n_players", "pct_unlucky"]].copy()
    print(out.to_string(index=False, float_format="%.3f"))
    print("  lost_games_TCI_pos = 패배 경기 중 TCI > 0 (상대 라이너보다 잘한 경기) 비율")
    print("  won_games_TCI_neg  = 승리 경기 중 TCI < 0 (상대 라이너보다 못한 경기) 비율")
    print("  n_unlucky          = 승률 50% 미만이지만 평균 TCI 상위 25%인 소환사 수")

    p1 = plot_split_half(summary)
    p2 = plot_winrate_vs_tci(players)
    print(f"\n그래프 저장: {p1}\n            {p2}")


if __name__ == "__main__":
    main()
