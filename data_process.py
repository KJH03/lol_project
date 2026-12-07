import glob
import json
import os
import re

import pandas as pd

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
# Feature 방식은 "격차(누적)"로 통일한다.
#   - 분 단위로 누적값을 계산하고, 블루 : 블루 - 레드 / 레드 : 레드 - 블루 로 격차를 구한다.
#   - 이벤트(킬, 와드, 오브젝트 등)도 분 단위로 누적한 뒤 같은 방식으로 격차를 구한다.
#   - 모델 입력으로는 FEATURE_MIN(15분) 시점의 값을 사용한다.
# Target은 경기 종료 시점의 "분당 격차"를 사용한다. (피처와 시점을 분리해서 데이터 누수 방지)
# 경로는 이 스크립트 파일이 있는 폴더 기준 (PyCharm 등에서 실행 위치가 달라도 동작)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "match_data")
CHALLENGER_FILE = os.path.join(BASE_DIR, "puuid_challengers.txt")
OUT_DIR = BASE_DIR
FEATURE_MIN = 15     # 피처 추출 시점 (분)
MIN_GAME_MIN = 20    # 이보다 짧은 경기(다시하기, 조기 항복)는 제외

LANES = ["TOP", "MIDDLE", "JUNGLE", "BOTTOM"]

# 라인별로 사용할 피처 (모두 격차)
LANE_FEATURES = {
    "TOP":    ["cs", "xp", "kills", "deaths", "soloKills", "plates", "towers", "grubHerald"],
    "MIDDLE": ["cs", "xp", "kills", "deaths", "assists", "soloKills", "plates", "kp"],
    "JUNGLE": ["jgCs", "xp", "kills", "deaths", "assists", "kp",
               "dragons", "grubHerald", "wardsPlaced", "wardsKilled"],
    "BOTTOM": ["cs", "xp", "kills", "deaths", "assists", "plates",
               "dragons", "wardsPlaced", "wardsKilled"],
}


def get_default_match_data(match, timeline, challengers):
    data = {}

    #게임의 기본정보
    #data는 우리가 원하는 정보를 추출하는데 필요한 틀이다.
    data["matchId"] = match["metadata"]["matchId"]
    data["gameDurationSec"] = match["info"]["gameDuration"]
    data["numFrames"] = len(timeline["info"]["frames"])
    tmp_teamId = match["info"]["participants"][0]["teamId"]
    tmp_win = match["info"]["participants"][0]["win"]
    data["blueWin"] = tmp_win if tmp_teamId == 100 else (not tmp_win)

    # 데이터 롤 초기화
    # [변경] 타겟을 저장할 "target" 키 추가
    for lane in LANES:
        data[lane] = {"blue": {"feature": {}, "target": {}}, "red": {"feature": {}, "target": {}}}
    data["BOTTOM"]["blue"]["participantId"] = {}
    data["BOTTOM"]["blue"]["challengerPuuid"] = {}
    data["BOTTOM"]["red"]["participantId"] = {}
    data["BOTTOM"]["red"]["challengerPuuid"] = {}
    # [추가] 타겟 검증(플레이어 일관성)을 위해 모든 플레이어의 puuid 저장
    data["BOTTOM"]["blue"]["puuid"] = {}
    data["BOTTOM"]["red"]["puuid"] = {}

    # lane별로 feature를 제외한 기본정보를 입력해준다
    # 기본정보는 participantId, challengerPuuid, teamId(Blue / Red)
    # 서로 구분되는 역할을 명시한 키 값은 teamPosition 이다.
    for p in match["info"]["participants"]:
        team = p["teamId"]
        side = "blue" if team == 100 else "red"
        pos = p["teamPosition"]
        pid = p["participantId"]
        puid = p["puuid"]
        is_chall = puid in challengers
        chall = puid if is_chall else None

        if pos == "TOP":
            data["TOP"][side]["teamId"] = team
            data["TOP"][side]["participantId"] = pid
            data["TOP"][side]["challengerPuuid"] = chall
            data["TOP"][side]["puuid"] = puid
        elif pos == "MIDDLE":
            data["MIDDLE"][side]["teamId"] = team
            data["MIDDLE"][side]["participantId"] = pid
            data["MIDDLE"][side]["challengerPuuid"] = chall
            data["MIDDLE"][side]["puuid"] = puid
        elif pos == "JUNGLE":
            data["JUNGLE"][side]["teamId"] = team
            data["JUNGLE"][side]["participantId"] = pid
            data["JUNGLE"][side]["challengerPuuid"] = chall
            data["JUNGLE"][side]["puuid"] = puid
        elif pos == "BOTTOM":
            data["BOTTOM"][side]["teamId"] = team
            data["BOTTOM"][side]["participantId"]["ADC"] = pid
            data["BOTTOM"][side]["challengerPuuid"]["ADC"] = chall
            data["BOTTOM"][side]["puuid"]["ADC"] = puid
        elif pos == "UTILITY":
            data["BOTTOM"][side]["teamId"] = team
            data["BOTTOM"][side]["participantId"]["SPT"] = pid
            data["BOTTOM"][side]["challengerPuuid"]["SPT"] = chall
            data["BOTTOM"][side]["puuid"]["SPT"] = puid
        else:
            # [변경] 다시하기 경기 등은 teamPosition이 빈 문자열 → 경기 자체를 제외
            return None

    # [추가] 라인 배정이 모두 정상인지 확인
    for lane in LANES:
        for side in ["blue", "red"]:
            if lane == "BOTTOM":
                if set(data[lane][side]["participantId"]) != {"ADC", "SPT"}:
                    return None
            elif "participantId" not in data[lane][side]:
                return None

    return data


# ---------------------------------------------------------------------------
# [추가] 공통 함수
# ---------------------------------------------------------------------------
def get_pids(data, lane, side):
    """라인의 participantId를 리스트로 반환 (BOTTOM은 ADC + SPT 두 명)"""
    pid = data[lane][side]["participantId"]
    return [pid["ADC"], pid["SPT"]] if lane == "BOTTOM" else [pid]


def get_cum_stats(timeline, pids, team_pids):
    """
    분 단위 누적 지표를 계산한다. (pids가 여러 명이면 합산)
      - participantFrames : cs, jgCs, xp (이미 누적값)
      - events            : 킬, 데스, 어시스트, 솔로킬, 와드, 포탑, 오브젝트 (직접 누적)
    반환 : {"cs": [0분, 1분, ...], "xp": [...], ...}
    """
    keys = ["cs", "jgCs", "xp", "kills", "deaths", "assists", "soloKills", "plates",
            "towers", "dragons", "grubHerald", "wardsPlaced", "wardsKilled", "kp"]
    cum = {k: [] for k in keys}
    ev = {k: 0 for k in keys}   # 이벤트 누적 카운터
    team_kills = 0

    for frame in timeline["info"]["frames"]:
        pf = frame["participantFrames"]

        # 1. participantFrames (누적값)
        cum["cs"].append(sum(pf[str(p)]["minionsKilled"] for p in pids))
        cum["jgCs"].append(sum(pf[str(p)]["jungleMinionsKilled"] for p in pids))
        cum["xp"].append(sum(pf[str(p)]["xp"] for p in pids))

        # 2. 이벤트 (프레임마다 누적)
        for event in frame["events"]:
            t = event["type"]
            killer = event.get("killerId")
            assists = event.get("assistingParticipantIds") or []

            if t == "CHAMPION_KILL":
                if killer in team_pids:
                    team_kills += 1
                if killer in pids:
                    ev["kills"] += 1
                    # 솔로킬은 어시스트가 없어야 한다.
                    if len(assists) == 0:
                        ev["soloKills"] += 1
                elif any(a in pids for a in assists):
                    ev["assists"] += 1
                if event.get("victimId") in pids:
                    ev["deaths"] += 1

            elif t == "WARD_PLACED":
                if event.get("creatorId") in pids and event.get("wardType") != "UNDEFINED":
                    ev["wardsPlaced"] += 1

            elif t == "WARD_KILL":
                if killer in pids:
                    ev["wardsKilled"] += 1

            elif t == "TURRET_PLATE_DESTROYED":
                if killer in pids:
                    ev["plates"] += 1

            elif t == "BUILDING_KILL":
                if killer in pids or any(a in pids for a in assists):
                    ev["towers"] += 1

            elif t == "ELITE_MONSTER_KILL":
                if killer in pids or any(a in pids for a in assists):
                    m = event.get("monsterType")
                    if m == "DRAGON":
                        ev["dragons"] += 1
                    elif m in ("RIFTHERALD", "HORDE"):   # HORDE = 공허 유충
                        ev["grubHerald"] += 1

        # 킬 관여율 = (킬 + 어시스트) / 팀 전체 킬
        ev["kp"] = (ev["kills"] + ev["assists"]) / team_kills if team_kills > 0 else 0.0

        for k in ["kills", "deaths", "assists", "soloKills", "plates", "towers",
                  "dragons", "grubHerald", "wardsPlaced", "wardsKilled", "kp"]:
            cum[k].append(ev[k])

    return cum


def get_lane_features(match, timeline, data, lane):
    """
    격차(누적) 방식으로 라인 피처를 계산해서 data[lane][side]["feature"]에 저장한다.
    블루 : 블루 - 레드, 레드 : 레드 - 블루
    저장 형태 : "xpDiffCum" : [0분 격차, 1분 격차, ...]
    """
    blue = get_cum_stats(timeline, get_pids(data, lane, "blue"), list(range(1, 6)))
    red = get_cum_stats(timeline, get_pids(data, lane, "red"), list(range(6, 11)))

    blue_feat, red_feat = {}, {}
    for f in LANE_FEATURES[lane]:
        diff = [b - r for b, r in zip(blue[f], red[f])]
        blue_feat[f"{f}DiffCum"] = diff
        red_feat[f"{f}DiffCum"] = [-d for d in diff]

    data[lane]["blue"]["feature"].update(blue_feat)
    data[lane]["red"]["feature"].update(red_feat)
    return blue_feat, red_feat


# 라인별 함수 (샘플 코드의 get_top_features 형식 유지)
def get_top_features(match, timeline, data):
    return get_lane_features(match, timeline, data, "TOP")

def get_middle_features(match, timeline, data):
    return get_lane_features(match, timeline, data, "MIDDLE")

def get_jungle_features(match, timeline, data):
    return get_lane_features(match, timeline, data, "JUNGLE")

def get_bottom_features(match, timeline, data):
    return get_lane_features(match, timeline, data, "BOTTOM")


# ---------------------------------------------------------------------------
# [추가] 타겟 원재료 계산 (경기 종료 시점, 분당 격차)
# ---------------------------------------------------------------------------
def get_lane_targets(match, data, lane):
    parts = {p["participantId"]: p for p in match["info"]["participants"]}
    minutes = data["gameDurationSec"] / 60

    def lane_sum(side, key):
        return sum(parts[p][key] for p in get_pids(data, lane, side))

    def team_sum(team_id, key):
        return sum(p[key] for p in parts.values() if p["teamId"] == team_id)

    for side, opp, my_t, op_t in [("blue", "red", 100, 200), ("red", "blue", 200, 100)]:
        data[lane][side]["target"] = {
            "goldDiffPM": (lane_sum(side, "goldEarned") - lane_sum(opp, "goldEarned")) / minutes,
            "dmgDiffPM": (lane_sum(side, "totalDamageDealtToChampions")
                          - lane_sum(opp, "totalDamageDealtToChampions")) / minutes,
            "teamGoldDiffPM": (team_sum(my_t, "goldEarned") - team_sum(op_t, "goldEarned")) / minutes,
            "visionDiffPM": (lane_sum(side, "visionScore") - lane_sum(opp, "visionScore")) / minutes,
        }


# ---------------------------------------------------------------------------
# [추가] data → 모델 학습용 행(row)으로 변환
# ---------------------------------------------------------------------------
def to_rows(data, lane, minute=FEATURE_MIN):
    """한 경기에서 블루 관점, 레드 관점 두 행을 만든다. 피처는 minute 시점의 값."""
    def n_chall(side):
        chall = data[lane][side]["challengerPuuid"]
        return sum(c is not None for c in chall.values()) if lane == "BOTTOM" else int(chall is not None)

    rows = []
    for side, opp in [("blue", "red"), ("red", "blue")]:
        win = data["blueWin"] if side == "blue" else (not data["blueWin"])
        puuid = data[lane][side]["puuid"]

        row = {"matchId": data["matchId"], "side": side, "win": int(win),
               "gameMin": round(data["gameDurationSec"] / 60, 2),
               # [추가] 플레이어 ID (BOTTOM은 원딜 기준, 서포터는 별도 열)
               "puuid": puuid["ADC"] if lane == "BOTTOM" else puuid,
               "numChallengers": n_chall(side), "oppNumChallengers": n_chall(opp)}
        if lane == "BOTTOM":
            row["sptPuuid"] = puuid["SPT"]
        for name, values in data[lane][side]["feature"].items():
            # xpDiffCum → xpDiff15
            row[name.replace("DiffCum", f"Diff{minute}")] = values[minute]
        for name, value in data[lane][side]["target"].items():
            row[f"tgt_{name}"] = value
        rows.append(row)
    return rows


def iter_match_files(data_dir):
    """match_data/match_{i}.json 과 timeline_{i}.json 을 짝지어 순회"""
    def idx(path):
        return int(re.search(r"match_(\d+)\.json$", path).group(1))

    match_files = sorted(glob.glob(os.path.join(data_dir, "match_*.json")), key=idx)
    for i, mf in enumerate(match_files, 1):
        print(f"[{i}/{len(match_files)}] {os.path.basename(mf)} 읽는 중...", flush=True)
        tf = os.path.join(data_dir, f"timeline_{idx(mf)}.json")
        if not os.path.exists(tf):
            print(f"[skip] timeline 없음: {tf}")
            continue
        with open(mf, "r", encoding="utf-8") as f:
            match = json.load(f)
        with open(tf, "r", encoding="utf-8") as f:
            timeline = json.load(f)
        for m, tl in zip(match, timeline):
            if m["metadata"]["matchId"] != tl["metadata"]["matchId"]:
                print(f"[skip] matchId 불일치: {m['metadata']['matchId']}")
                continue
            yield m, tl


def main():
    if os.path.exists(CHALLENGER_FILE):
        with open(CHALLENGER_FILE, "r", encoding="utf-8") as f:
            challengers = set(f.read().splitlines())
    else:
        print(f"[경고] 챌린저 파일 없음: {CHALLENGER_FILE} → numChallengers는 모두 0으로 저장")
        challengers = set()

    if not glob.glob(os.path.join(DATA_DIR, "match_*.json")):
        print(f"[오류] match_*.json 파일을 찾을 수 없음: {DATA_DIR}")
        return

    feature_funcs = {"TOP": get_top_features, "MIDDLE": get_middle_features,
                     "JUNGLE": get_jungle_features, "BOTTOM": get_bottom_features}
    all_rows = {lane: [] for lane in LANES}
    n_total = n_used = 0

    for m, tl in iter_match_files(DATA_DIR):
        n_total += 1
        data = get_default_match_data(m, tl, challengers)
        if data is None:                                   # 라인 배정 오류
            continue
        if data["gameDurationSec"] < MIN_GAME_MIN * 60:    # 짧은 경기
            continue
        if data["numFrames"] <= FEATURE_MIN:               # 15분 프레임 없음
            continue

        try:
            for lane in LANES:
                feature_funcs[lane](m, tl, data)
                get_lane_targets(m, data, lane)
        except (KeyError, IndexError) as e:
            print(f"[skip] {data['matchId']}: {e!r}")
            continue

        for lane in LANES:
            all_rows[lane].extend(to_rows(data, lane))
        n_used += 1
        if n_total % 500 == 0:
            print(f"  처리한 경기 {n_total}개 (사용 {n_used}개)", flush=True)

    print(f"전체 경기 {n_total}개 중 {n_used}개 사용")
    for lane in LANES:
        df = pd.DataFrame(all_rows[lane])
        path = os.path.join(OUT_DIR, f"tci_dataset_{lane}.csv")
        df.to_csv(path, index=False)
        print(f"{lane}: {len(df)}행 → {path}")


if __name__ == "__main__":
    main()