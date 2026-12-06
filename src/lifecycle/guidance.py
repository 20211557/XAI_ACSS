"""Stage 3: reasons for the month-12 review result and behavior-based guidance for the next review.

For each guided account (configs/lifecycle.yaml, guidance):
- reasons: the behavior inputs that raise this account's B-score PD the most, from the logistic model
  (standardized coefficient x standardized value), as plain sentences.
- what-if: a review looks at the last observation_months months. For each horizon h (guidance.horizons,
  tried in order) we extend the real records by h months of on-time loan payments, on-time telecom and
  utility bills, spending consistency at its recent level and a fixed line use u (every value in the
  grid), rebuild the review window, rescore it, and keep the highest u that still reaches bar + margin.
  Old late or missed months leave the window with time; they are never erased (charter: late counts
  cannot decrease).
- keep rate: the share of refit B-scores (robustness in the config) that still score the path at or
  above the bar. Computed for the chosen path and, for comparison, for the first horizon without margin.

Customer messages name behaviors and amounts only, never the score or the model. The exact projected
scores stay in the internal columns. Educational use only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.lifecycle.behavior import ALT_FEATURES, ALT_HABIT, window_features
from src.lifecycle.bscore import bscore_inputs, make_model
from src.models.scoring import pd_to_score

DPD_LABEL = {1: ("1~29일", "1-29 days"), 2: ("30~59일", "30-59 days"), 3: ("60~89일", "60-89 days")}
AT_APPROVAL = ("승인 당시 신용평가 결과", "credit assessment at approval")   # not actionable, never suggested
CUT = ("decrease", "suspend")


def _reason_text(feature: str, value: float) -> tuple[str, str]:
    if feature == "late_months":
        return f"최근 12개월 중 {int(value)}개월 연체", f"late in {int(value)} of the last 12 months"
    if feature == "late_last3":
        return f"최근 3개월 중 {int(value)}개월 연체", f"late in {int(value)} of the last 3 months"
    if feature == "max_dpd":
        ko, en = DPD_LABEL.get(int(value), ("", ""))
        return f"가장 긴 연체 {ko}", f"longest delay {en}"
    if feature == "util_mean":
        return f"12개월 평균 한도 사용률 {value:.0%}", f"average line use {value:.0%} over 12 months"
    if feature == "util_last3":
        return f"최근 3개월 평균 한도 사용률 {value:.0%}", f"line use {value:.0%} in the last 3 months"
    if feature == "util_trend":
        return (f"처음 3개월보다 최근 3개월 사용률 {value * 100:+.0f}%p",
                f"line use {value * 100:+.0f} points vs the first 3 months")
    if feature == "telecom_missed_months":
        return f"최근 12개월 중 통신비 {int(value)}개월 미납", f"telecom bill missed in {int(value)} of 12 months"
    if feature == "utility_missed_months":
        return f"최근 12개월 중 공과금 {int(value)}개월 미납", f"utility bill missed in {int(value)} of 12 months"
    if feature == "spending_inconsistency":
        return f"소비 일관성 {100 - value:.0f}/100", f"spending consistency {100 - value:.0f}/100"
    raise KeyError(feature)


def target_scores(cfg: dict, scoring_cfg: dict) -> dict[str, int]:
    """Score bars from the action table and the grade cutoffs: "increase" = lowest score of a grade whose
    action is increase; "restore" = lowest score of a grade that is neither decrease nor suspend."""
    cut = {g["grade"]: g["min_score"] for g in scoring_cfg["grades"]}
    act = {g: a["action"] for g, a in cfg["actions"].items()}
    return {"increase": min(cut[g] for g, a in act.items() if a == "increase"),
            "restore": min(cut[g] for g, a in act.items() if a not in CUT)}


def goals(tier: np.ndarray, action: np.ndarray, cfg: dict) -> np.ndarray:
    """Goal per account: cut lines aim to be restored first; other eligible lines aim for an increase
    (or to keep one already given). Accounts outside the eligible tiers that were not cut are not guided."""
    eligible = np.isin(tier, cfg["increase"]["eligible_tiers"])
    cut = np.isin(action, CUT)
    return np.select([cut, eligible & (action == "increase"), eligible],
                     ["restore", "keep_increase", "increase"], default="none")


def reasons(model, X: pd.DataFrame, behavior: list[str], k: int) -> list[list[str]]:
    """Up to k behavior inputs per row that push the PD above the population average, largest first."""
    scaler, lr = model[0], model[-1]
    z = (X.to_numpy(float) - scaler.mean_) / scaler.scale_
    contrib = z * lr.coef_[0]
    cols = list(X.columns)
    keep = np.array([c in behavior for c in cols])
    out = []
    for row in contrib:
        order = [j for j in np.argsort(-row) if keep[j] and row[j] > 0][:k]
        out.append([cols[j] for j in order])
    return out


def extend(months: dict[str, np.ndarray], horizon: int, u: float, window: int, bills_on_time: bool = True
           ) -> dict[str, np.ndarray]:
    """The review window `horizon` months from now: the last window - horizon real months, then horizon
    assumed months (loan paid on time, line use u, bills on time or as in the last horizon months,
    spending consistency at its last-3-month level)."""
    keep = window - horizon
    n = len(months["dpd"])

    def join(arr, future):
        return np.hstack([np.asarray(arr)[:, window - keep:], future])

    out = {"dpd": join(months["dpd"], np.zeros((n, horizon), int)),
           "utilization": join(months["utilization"], np.full((n, horizon), u))}
    if all(c in months for c in ALT_HABIT):
        for col in ("telecom_paid", "utility_paid"):
            past = np.asarray(months[col])
            future = np.ones((n, horizon), int) if bills_on_time else past[:, window - horizon:]
            out[col] = join(past, future)
        spend = np.asarray(months["spending_consistency"], float)
        out["spending_consistency"] = join(spend, np.repeat(spend[:, -3:].mean(1, keepdims=True), horizon, 1))
    return out


def what_if_scores(model, months: dict[str, np.ndarray], a_pd: np.ndarray, grid: list[float], cfg: dict,
                   scoring_cfg: dict, horizon: int, bills_on_time: bool = True) -> np.ndarray:
    """Projected B-score (accounts x grid) at the review `horizon` months from now."""
    out = np.empty((len(a_pd), len(grid)), int)
    for j, u in enumerate(grid):
        X = bscore_inputs(window_features(extend(months, horizon, u, cfg["observation_months"], bills_on_time)),
                          a_pd, cfg)
        out[:, j] = pd_to_score(model.predict_proba(X)[:, 1], scoring_cfg)
    return out


def required_util(proj: np.ndarray, target: np.ndarray, grid: list[float]) -> np.ndarray:
    """Highest grid utilization whose projected score reaches the target (NaN when none does).
    Scores fall as utilization rises, so this is the easiest path."""
    ok = proj >= np.asarray(target)[:, None]
    last = len(grid) - 1 - np.argmax(ok[:, ::-1], axis=1)
    return np.where(ok.any(1), np.asarray(grid, float)[last], np.nan)


def refit_models(X: pd.DataFrame, y: np.ndarray, cfg: dict) -> list:
    """B-scores refit on random samples of the B-score population (configs/lifecycle.yaml robustness)."""
    r = cfg["guidance"]["robustness"]
    y = np.asarray(y)
    out = []
    for k in range(r["models"]):
        idx = np.random.default_rng(r["seed"] + k).choice(len(X), int(round(r["sample_share"] * len(X))),
                                                          replace=False)
        out.append(make_model(cfg).fit(X.iloc[idx], y[idx]))
    return out


def keep_rates(refits: list, months: dict[str, np.ndarray], a_pd: np.ndarray, required: np.ndarray,
               horizon: np.ndarray, bar: np.ndarray, grid: list[float], cfg: dict, scoring_cfg: dict
               ) -> np.ndarray:
    """Share of refits that score each path (utilization `required` at `horizon`) at or above its bar.
    NaN where there is no path."""
    required, horizon = np.asarray(required, float), np.asarray(horizon, float)
    has = ~np.isnan(required)
    col = np.searchsorted(np.asarray(grid, float), np.where(has, required, grid[0]))
    passed = np.zeros(len(required))
    for h in np.unique(horizon[has]).astype(int):
        m = has & (horizon == h)
        sub = {k: np.asarray(v)[m] for k, v in months.items()}
        for model in refits:
            s = what_if_scores(model, sub, a_pd[m], grid, cfg, scoring_cfg, h)
            passed[m] += s[np.arange(m.sum()), col[m]] >= bar[m]
    return np.where(has, passed / len(refits), np.nan)


GOAL_TEXT = {"increase": ("한도 증액 대상", "eligible for a higher line"),
             "keep_increase": ("증액된 한도 유지 대상", "able to keep the higher line"),
             "restore": ("한도 회복 대상", "eligible to have the line restored")}


def message(goal: str, horizon: int | None, horizons: list[int], required: float, current: float,
            line: float, bills: bool) -> tuple[str, str]:
    """Customer message: behaviors and amounts (KRW 10,000) only. horizon None = not reachable in time."""
    goal_ko, goal_en = GOAL_TEXT[goal]
    pay_ko = "대출 상환금과 통신비·공과금을" if bills else "대출 상환금을"
    pay_en = "your loan, telecom and utility bills" if bills else "your loan"
    if horizon is None:
        last = horizons[-1]
        return (f"{last}개월 안에 기준에 도달하기는 어렵습니다. 매달 {pay_ko} 제때 내고 한도 사용을 줄이시면, "
                "기록이 쌓이면서 이후 재평가에서 개선될 수 있습니다.",
                f"The bar is unlikely to be reached within {last} months. Paying {pay_en} on time every month "
                "and using less of the line builds a record that can improve later reviews.")
    pre_ko = f"{horizons[0]}개월 안에는 어렵지만, " if horizon != horizons[0] else ""
    pre_en = f"Not within {horizons[0]} months, but: " if horizon != horizons[0] else ""
    # Amounts only: utilization is measured against the line granted at approval, while the line itself
    # may have been cut or stepped up at month 12, so a share "of the line" would mislead.
    def krw(share: float) -> str:        # line is in KRW 10,000
        return f"{round(share * line) * 10_000:,} KRW"

    if current <= required:
        use_ko = f"한도 사용 잔액을 지금 수준(약 {round(current * line)}만 원) 이하로"
        use_en = f"keep the balance at or below today's level (about {krw(current)})"
    else:
        use_ko = f"한도 사용 잔액을 {round(required * line)}만 원 이하로"
        use_en = f"keep the balance at or below {krw(required)}"
    return (f"{pre_ko}앞으로 {horizon}개월 동안 매달 {pay_ko} 제때 내고, {use_ko} 유지하시면, "
            f"{horizon}개월 뒤 재평가에서 {goal_ko}이 될 수 있습니다.",
            f"{pre_en}pay {pay_en} on time every month for the next {horizon} months and {use_en}; "
            f"you can then be {goal_en} at the review in {horizon} months.")


def build_guidance(model, X: pd.DataFrame, months: dict[str, np.ndarray], a_pd: np.ndarray, tier: np.ndarray,
                   action: np.ndarray, b_score: np.ndarray, line: np.ndarray, cfg: dict, scoring_cfg: dict,
                   refits: list, index=None) -> pd.DataFrame:
    """One row per guided account: reasons, the easiest path (first horizon that reaches bar + margin),
    its keep rate under refits, comparisons for the first horizon (no margin, no bill payments), messages."""
    g = cfg["guidance"]
    grid = sorted(g["utilization_grid"])
    horizons = list(g["horizons"])
    first = horizons[0]
    bills = all(f in cfg["bscore"]["features"] for f in ALT_FEATURES)
    bars = target_scores(cfg, scoring_cfg)
    goal = goals(tier, action, cfg)
    if (goal == "none").any():
        raise ValueError("build_guidance got accounts that are not guided (see guidance.goals)")
    target = np.array([bars["restore" if gl == "restore" else "increase"] for gl in goal])
    n = len(X)

    required, chosen = np.full(n, np.nan), np.full(n, np.nan)
    proj_first = None
    for h in horizons:
        proj = what_if_scores(model, months, a_pd, grid, cfg, scoring_cfg, h)
        proj_first = proj if proj_first is None else proj_first
        req = required_util(proj, target + g["margin"], grid)
        new = np.isnan(chosen) & ~np.isnan(req)
        required[new], chosen[new] = req[new], h
    achievable = ~np.isnan(chosen)
    keep = keep_rates(refits, months, a_pd, required, chosen, target, grid, cfg, scoring_cfg)
    # Comparisons on the first horizon: no margin; and without paying the bills on time
    req_exact = required_util(proj_first, target, grid)
    keep_exact = keep_rates(refits, months, a_pd, req_exact, np.full(n, first), target, grid, cfg, scoring_cfg)
    req_no_bills = required_util(what_if_scores(model, months, a_pd, grid, cfg, scoring_cfg, first,
                                                bills_on_time=False), target + g["margin"], grid)

    current = np.asarray(months["utilization"], float)[:, -3:].mean(1)
    why = reasons(model, X, cfg["bscore"]["features"], g["max_reasons"])
    rows = []
    for i in range(n):
        h = None if np.isnan(chosen[i]) else int(chosen[i])
        ko, en = message(goal[i], h, horizons, required[i], current[i], line[i], bills)
        # No behavior input above average risk: the bar is missed because of the score at approval
        texts = [_reason_text(f, X.iloc[i][f]) for f in why[i]] or [AT_APPROVAL]
        rows.append({
            "tier": tier[i], "action": action[i], "line": float(line[i]), "b_score": int(b_score[i]),
            "target_score": int(target[i]), "path_score": int(target[i] + g["margin"]), "goal": goal[i],
            "achievable": bool(achievable[i]), "horizon_months": h,
            "required_util": None if np.isnan(required[i]) else float(required[i]),
            "required_amount": None if np.isnan(required[i]) else round(float(required[i] * line[i])),
            "keep_rate": None if np.isnan(keep[i]) else float(keep[i]),
            "required_util_first_exact": None if np.isnan(req_exact[i]) else float(req_exact[i]),
            "keep_rate_first_exact": None if np.isnan(keep_exact[i]) else float(keep_exact[i]),
            "achievable_first_without_bills": bool(not np.isnan(req_no_bills[i])),
            "current_util": round(float(current[i]), 3),
            "current_amount": round(float(current[i] * line[i])),
            "best_projected_score_first": int(proj_first[i].max()),
            "reasons_ko": "; ".join(t[0] for t in texts), "reasons_en": "; ".join(t[1] for t in texts),
            "message_ko": ko, "message_en": en,
        })
    return pd.DataFrame(rows, index=index)


def summarize_guidance(gd: pd.DataFrame, thin: np.ndarray, horizons: list[int], n_examples: int, seed: int,
                       min_keep_rate: float) -> dict:
    """Shares per group (by horizon, on track, needs lower use), required amounts, keep rates, the value
    of the margin and of bill payments on the first horizon, and a few example messages."""
    first = horizons[0]

    def keep_stats(rates: pd.Series) -> dict:
        r = rates.dropna()
        if r.empty:
            return {"paths": 0}
        return {"paths": int(len(r)), "mean": round(float(r.mean()), 4),
                "share_at_or_above_min": round(float((r >= min_keep_rate).mean()), 4)}

    def share(mask) -> float:
        return round(float(np.mean(mask)), 4)

    def stats(m: np.ndarray) -> dict:
        part = gd[m]
        if part.empty:
            return {"accounts": 0}
        ach = part["achievable"]
        on_track = ach & (part["current_util"] <= part["required_util"].fillna(-1))
        out = {"accounts": int(len(part)), "achievable_share": share(ach)}
        for h in horizons:
            out[f"achievable_at_{h}m_share"] = share(part["horizon_months"] == h)
        out |= {
            "not_achievable_share": share(~ach),
            "on_track_share": share(on_track),
            "needs_lower_use_share": share(ach & ~on_track),
            "median_required_util": None if not ach.any() else float(part.loc[ach, "required_util"].median()),
            "median_required_amount": None if not ach.any() else float(part.loc[ach, "required_amount"].median()),
            "keep_rate": keep_stats(part["keep_rate"]),
            f"achievable_at_{first}m_without_margin_share": share(part["required_util_first_exact"].notna()),
            f"keep_rate_at_{first}m_without_margin": keep_stats(part["keep_rate_first_exact"]),
            f"achievable_at_{first}m_without_bill_payments_share": share(part["achievable_first_without_bills"]),
        }
        return out

    groups = {"small_tier": gd["tier"].eq("small").to_numpy(),
              "standard_cut": (gd["tier"].eq("standard") & gd["action"].isin(CUT)).to_numpy()}
    out = {}
    for name, m in groups.items():
        out[name] = {"all": stats(m), "thin_filers": stats(m & thin)}
        for a in ("increase", "keep", "decrease", "suspend"):
            s = stats(m & gd["action"].eq(a).to_numpy())
            if s["accounts"]:
                out[name][f"action_{a}"] = s
    rng = np.random.default_rng(seed)
    examples = []
    kinds = {f"{h}m": gd["horizon_months"].eq(h).to_numpy() for h in horizons} | {
        "not_achievable": ~gd["achievable"].to_numpy()}
    for name, m in groups.items():
        for kind, km in kinds.items():
            pool = np.flatnonzero(m & km)
            for i in rng.choice(pool, min(n_examples, len(pool)), replace=False):
                r = gd.iloc[i]
                examples.append({"group": name, "kind": kind, "action": r["action"],
                                 "reasons_ko": r["reasons_ko"], "message_ko": r["message_ko"],
                                 "reasons_en": r["reasons_en"], "message_en": r["message_en"]})
    out["examples"] = examples
    return out
