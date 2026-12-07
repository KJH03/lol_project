"""
TCI 모델링: 타겟 검증 → 모델 비교 → 최종 모델 해석

[Step A] 타겟 후보 검증 (승패와 독립적인 근거)
  1) 플레이어 일관성 ICC : 같은 플레이어의 여러 경기에서 타겟 값이 얼마나 일관된가
     - 경기력 지표라면 실력이 반영되어 같은 플레이어는 비슷한 값을 보여야 함
     - 팀원/운의 영향이 큰 지표(예: 승패)는 ICC가 낮게 나옴 → 비교 기준으로 승패의 ICC도 함께 계산
  2) 챌린저 구분력 AUC : 챌린저와 비챌린저가 맞붙은 경우, 타겟이 챌린저 쪽을 높게 평가하는가
     - puuid_challengers.txt가 있어야 계산 가능
  (참고) 승패 예측 AUC도 함께 출력

[Step B] 모델 비교 (15분 피처 → 타겟 회귀)
  Ridge(선형) / GradientBoosting(트리 앙상블) / MLP(신경망)
  손실함수 MSE, 평가지표 RMSE, MAE, R²
  GroupKFold(5, group=matchId): 같은 경기의 blue/red 행이 학습·검증에 동시에 들어가지 않도록

[Step C] 최종 모델 해석
  - 예측된 TCI(out-of-fold)가 승패를 얼마나 예측하는지 (AUC)
  - Permutation importance (+ shap 설치 시 SHAP 요약 그래프)

사용법:
  data_process.py와 같은 폴더에 두고 실행
  python tci_model.py
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
LANES = ["TOP", "MIDDLE", "JUNGLE", "BOTTOM"]
SEED = 42

# 라인별 최종 타겟 구성 (Z-score 정규화 후 합산)
LANE_TARGET = {
    "TOP":    ["tgt_goldDiffPM", "tgt_dmgDiffPM"],
    "MIDDLE": ["tgt_goldDiffPM", "tgt_dmgDiffPM"],
    "JUNGLE": ["tgt_goldDiffPM", "tgt_dmgDiffPM"],   # 팀 골드(ICC 0.005)는 개인 실력을 반영하지 못해 피해량으로 교체
    "BOTTOM": ["tgt_goldDiffPM", "tgt_dmgDiffPM", "tgt_visionDiffPM"],
}


def zsum(df, cols):
    """여러 타겟을 Z-score로 정규화 후 합산 → 단위 차이로 인한 정보 손실 방지"""
    z = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0)
    return z.sum(axis=1)


def get_models():
    return {
        # 계열별 대표 모델 3개: 선형 / 트리 앙상블 / 신경망
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "GradBoost": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                          early_stopping=True, max_iter=1000, random_state=SEED)),
    }


# ---------------------------------------------------------------------------
# Step A. 타겟 후보 검증
# ---------------------------------------------------------------------------
MIN_GAMES = 10   # ICC 계산 시 플레이어별 최소 경기 수


def icc1(values, players, min_games=MIN_GAMES):
    """
    ICC(1) : 일원배치 분산분석 기반 급내상관계수
      ICC = (MSB - MSW) / (MSB + (n0 - 1) * MSW)
      MSB = 플레이어 간 평균제곱, MSW = 플레이어 내 평균제곱, n0 = 보정된 평균 경기 수
    0에 가까우면 플레이어와 무관(운/팀원), 1에 가까우면 플레이어 실력이 값을 결정
    """
    d = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(players)}).dropna()
    d = d[d.groupby("g")["v"].transform("size") >= min_games]
    k, n = d["g"].nunique(), len(d)
    if k < 2:
        return np.nan, k
    gm = d.groupby("g")["v"].agg(["mean", "size"])
    msb = (gm["size"] * (gm["mean"] - d["v"].mean()) ** 2).sum() / (k - 1)
    msw = ((d["v"] - d.groupby("g")["v"].transform("mean")) ** 2).sum() / (n - k)
    n0 = (n - (gm["size"] ** 2).sum() / n) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw), k


def challenger_auc(values, df):
    """내 라인과 상대 라인의 챌린저 수가 다른 경우만 골라, 타겟이 챌린저 쪽을 높게 평가하는지 AUC로 측정"""
    if "oppNumChallengers" not in df or df["numChallengers"].sum() == 0:
        return np.nan, 0
    mask = df["numChallengers"] != df["oppNumChallengers"]
    if mask.sum() == 0:
        return np.nan, 0
    label = (df.loc[mask, "numChallengers"] > df.loc[mask, "oppNumChallengers"]).astype(int)
    return roc_auc_score(label, np.asarray(values)[mask.to_numpy()]), int(mask.sum())


def validate_targets(df, lane, groups, cv):
    candidates = {c: df[c] for c in df.columns if c.startswith("tgt_")}
    candidates["COMBO(" + "+".join(c.replace("tgt_", "") for c in LANE_TARGET[lane]) + ")"] = zsum(df, LANE_TARGET[lane])
    candidates["win (비교 기준)"] = df["win"]

    res = []
    for name, s in candidates.items():
        row = {"target": name}
        if "puuid" in df:
            row["player_ICC"], row["n_players"] = icc1(s, df["puuid"])
        row["challenger_AUC"], row["n_pairs"] = challenger_auc(s, df)

        # (참고) 승패 예측력
        if name.startswith("win"):
            row["win_AUC"] = np.nan
        else:
            X = s.to_numpy().reshape(-1, 1)
            prob = np.zeros(len(df))
            for tr, te in cv.split(X, df["win"], groups):
                clf = LogisticRegression().fit(X[tr], df["win"].iloc[tr])
                prob[te] = clf.predict_proba(X[te])[:, 1]
            row["win_AUC"] = roc_auc_score(df["win"], prob)
        res.append(row)

    out = pd.DataFrame(res)
    if "puuid" not in df:
        print("  [경고] puuid 열이 없음 → data_process.py를 다시 실행해야 ICC 계산 가능")
    return out.sort_values("player_ICC" if "player_ICC" in out else "win_AUC", ascending=False)


# ---------------------------------------------------------------------------
# Step B. 모델 비교
# ---------------------------------------------------------------------------
def compare_models(X, y, groups, cv):
    res, oof_all = [], {}
    for name, model in get_models().items():
        oof = np.zeros(len(y))
        fold_rmse = []
        for tr, te in cv.split(X, y, groups):
            model.fit(X.iloc[tr], y.iloc[tr])
            oof[te] = model.predict(X.iloc[te])
            fold_rmse.append(np.sqrt(mean_squared_error(y.iloc[te], oof[te])))
        oof_all[name] = oof
        res.append({"model": name,
                    "RMSE": np.sqrt(mean_squared_error(y, oof)),
                    "RMSE_std": np.std(fold_rmse),
                    "MAE": mean_absolute_error(y, oof),
                    "R2": r2_score(y, oof)})
    return pd.DataFrame(res).sort_values("RMSE"), oof_all


# ---------------------------------------------------------------------------
# Step C. 최종 모델 해석
# ---------------------------------------------------------------------------
def explain(best_name, X, y, lane, out_dir):
    model = get_models()[best_name].fit(X, y)
    pi = permutation_importance(model, X, y, n_repeats=10, random_state=SEED)
    imp = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    # 선형 모델이면 계수도 함께 저장 (표준화된 피처 1SD 증가당 TCI 변화량)
    if best_name == "Ridge":
        imp["coef"] = imp["feature"].map(dict(zip(X.columns, model[-1].coef_)))

    try:
        import shap
        import matplotlib.pyplot as plt
        explainer = shap.Explainer(model.predict, X.sample(min(500, len(X)), random_state=SEED))
        sv = explainer(X.sample(min(1000, len(X)), random_state=SEED))
        shap.summary_plot(sv, show=False)
        plt.title(f"{lane} TCI - SHAP ({best_name})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_{lane}.png"), dpi=150)
        plt.close()
    except ImportError:
        pass
    return imp


def run_lane(lane, data_dir, out_dir):
    df = pd.read_csv(os.path.join(data_dir, f"tci_dataset_{lane}.csv"))
    feat_cols = [c for c in df.columns if "Diff" in c and not c.startswith("tgt_")]
    groups = df["matchId"]
    cv = GroupKFold(n_splits=5)

    print(f"\n{'=' * 70}\n[{lane}] 학습 데이터 {len(df)}행 ({df['matchId'].nunique()}경기 × 블루/레드), 피처 {len(feat_cols)}개")

    tv = validate_targets(df, lane, groups, cv)
    print(f"\n[Step A] 타겟 후보 검증 (ICC: {MIN_GAMES}경기 이상 플레이어 기준)")
    print(tv.to_string(index=False, float_format="%.3f"))

    X = df[feat_cols]
    y = zsum(df, LANE_TARGET[lane])
    mr, oof = compare_models(X, y, groups, cv)
    print(f"\n[Step B] 모델 비교 (타겟 = {' + '.join(LANE_TARGET[lane])}, Z-score 합)")
    print(mr.to_string(index=False, float_format="%.3f"))

    best = mr.iloc[0]["model"]
    tci_auc = roc_auc_score(df["win"], oof[best])
    print(f"\n[Step C] 최종 모델: {best} | 예측 TCI(15분 피처만 사용)의 승패 AUC = {tci_auc:.3f}")
    imp = explain(best, X, y, lane, out_dir)
    print(imp.to_string(index=False, float_format="%.3f"))

    pred = df[["matchId", "side", "win"]].copy()
    pred["TCI_true"] = y
    pred["TCI_pred"] = oof[best]
    pred.to_csv(os.path.join(out_dir, f"tci_predictions_{lane}.csv"), index=False)

    tv.insert(0, "lane", lane)
    mr.insert(0, "lane", lane)
    imp.insert(0, "lane", lane)
    return tv, mr, imp, {"lane": lane, "best_model": best, "TCI_win_AUC": tci_auc}


def main():
    ap = argparse.ArgumentParser()
    base = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data_dir", default=base)
    ap.add_argument("--out_dir", default=os.path.join(base, "results"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tvs, mrs, imps, summ = [], [], [], []
    for lane in LANES:
        tv, mr, imp, s = run_lane(lane, args.data_dir, args.out_dir)
        tvs.append(tv); mrs.append(mr); imps.append(imp); summ.append(s)

    pd.concat(tvs).to_csv(os.path.join(args.out_dir, "target_validation.csv"), index=False)
    pd.concat(mrs).to_csv(os.path.join(args.out_dir, "model_comparison.csv"), index=False)
    pd.concat(imps).to_csv(os.path.join(args.out_dir, "feature_importance.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    # README에 붙여넣을 마크다운 표 저장
    md = []
    for name, d in [("타겟 후보 검증 (2.1)", pd.concat(tvs)), ("모델 비교 (3.2)", pd.concat(mrs)),
                    ("최종 모델 요약 (3.2)", pd.DataFrame(summ)), ("피처 중요도", pd.concat(imps))]:
        md.append(f"### {name}\n")
        try:
            md.append(d.to_markdown(index=False, floatfmt=".3f"))
        except ImportError:
            md.append("(pip install tabulate 후 다시 실행하면 표가 생성됩니다)")
        md.append("\n")
    with open(os.path.join(args.out_dir, "results_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\n결과 저장: {args.out_dir}")


if __name__ == "__main__":
    main()