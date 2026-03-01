from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd


# ----------------------------
# Models
# ----------------------------

@dataclass(frozen=True)
class Badge:
    id: str
    title: str
    desc: str
    icon: str
    unlocked: bool


@dataclass(frozen=True)
class GamificationResult:
    low_spend_streak_days: int
    low_spend_threshold_gbp: float
    this_month_spend: float
    last_month_spend: float
    saved_vs_last_month: float  # positive means you saved money
    badges: List[Badge]
    newly_unlocked_badge_ids: List[str]
    xp: int
    level: int
    xp_to_next_level: int


# ----------------------------
# Helpers
# ----------------------------

def _today() -> date:
    return datetime.now().date()

def _start_of_month(d: date) -> date:
    return date(d.year, d.month, 1)

def _end_of_month(d: date) -> date:
    # next month first day minus 1
    if d.month == 12:
        nm = date(d.year + 1, 1, 1)
    else:
        nm = date(d.year, d.month + 1, 1)
    return nm - timedelta(days=1)

def _prev_month_any_day(d: date) -> date:
    # pick the 15th of previous month safely
    if d.month == 1:
        return date(d.year - 1, 12, 15)
    return date(d.year, d.month - 1, 15)

def _to_dt_series(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_datetime(df[col], errors="coerce").dt.tz_localize(None)

def _ensure_amount_signed(amount: float, expense_is_positive: bool) -> float:
    """
    We assume standard convention: expenses negative, income positive.
    If your CSV stores expenses as positive, set expense_is_positive=True
    and we flip the sign to make them negative.
    """
    amt = float(amount)
    return -amt if expense_is_positive else amt


def normalize_transactions(
    df: pd.DataFrame,
    date_col: str = "date",
    amount_col: str = "amount",
    expense_is_positive: bool = False,
) -> pd.DataFrame:
    """
    Returns df with:
      - date: datetime
      - amount: float (expenses negative, income positive)
    """
    if date_col not in df.columns or amount_col not in df.columns:
        raise ValueError(f"Missing required columns: {date_col}, {amount_col}")

    out = df.copy()
    out["date"] = _to_dt_series(out, date_col)
    out = out.dropna(subset=["date"])

    out["amount"] = pd.to_numeric(out[amount_col], errors="coerce").fillna(0.0)
    out["amount"] = out["amount"].apply(lambda x: _ensure_amount_signed(x, expense_is_positive))

    # Keep only needed columns + preserve others
    cols = ["date", "amount"] + [c for c in out.columns if c not in ("date", "amount")]
    return out[cols]


def daily_spend_map(tx: pd.DataFrame) -> Dict[date, float]:
    """
    Returns {day: spend} where spend is positive GBP for that day.
    Only counts expenses (amount < 0).
    """
    if tx.empty:
        return {}

    tmp = tx.copy()
    tmp["day"] = tmp["date"].dt.date
    tmp["spend"] = tmp["amount"].apply(lambda a: abs(a) if a < 0 else 0.0)
    grouped = tmp.groupby("day")["spend"].sum()
    return {d: float(v) for d, v in grouped.items()}


# ----------------------------
# Core metrics
# ----------------------------

def low_spend_streak(
    tx: pd.DataFrame,
    threshold_gbp: float = 10.0,
    today: Optional[date] = None,
) -> int:
    """
    Counts consecutive days ending today where total daily spending <= threshold.
    Capped to the current month only (streak resets each month).
    """
    today = today or _today()
    month_start = _start_of_month(today)
    days_passed = (today - month_start).days + 1  # inclusive
    spend_by_day = daily_spend_map(tx)

    streak = 0
    for i in range(days_passed):
        day = today - timedelta(days=i)
        spend = spend_by_day.get(day, 0.0)
        if spend <= threshold_gbp:
            streak += 1
        else:
            break
    return streak


def spend_in_range(tx: pd.DataFrame, start: date, end: date) -> float:
    """
    Total spending (positive number) in [start, end]. Expenses only.
    """
    if tx.empty:
        return 0.0
    mask = (tx["date"].dt.date >= start) & (tx["date"].dt.date <= end)
    subset = tx.loc[mask]
    spend = subset["amount"].apply(lambda a: abs(a) if a < 0 else 0.0).sum()
    return float(spend)


def saved_vs_last_month(tx: pd.DataFrame, today: Optional[date] = None) -> Tuple[float, float, float]:
    """
    Returns (this_month_spend, last_month_spend, saved)
    saved = last - this (positive means you spent less this month).
    """
    today = today or _today()
    this_start = _start_of_month(today)
    this_end = _end_of_month(today)

    pm = _prev_month_any_day(today)
    last_start = _start_of_month(pm)
    last_end = _end_of_month(pm)

    this_spend = spend_in_range(tx, this_start, this_end)
    last_spend = spend_in_range(tx, last_start, last_end)
    saved = last_spend - this_spend
    return this_spend, last_spend, saved


def month_activity(tx: pd.DataFrame, today: Optional[date] = None) -> Tuple[int, int]:
    """
    Returns (no_spend_days_this_month, active_spend_days_this_month)
    """
    today = today or _today()
    start = _start_of_month(today)
    end = _end_of_month(today)
    spend_by_day = daily_spend_map(tx)

    no_spend = 0
    active = 0

    d = start
    while d <= end:
        spend = spend_by_day.get(d, 0.0)
        if spend == 0.0:
            no_spend += 1
        if spend > 0.0:
            active += 1
        d += timedelta(days=1)

    return no_spend, active


# ----------------------------
# Badges
# ----------------------------

def badge_definitions() -> List[Dict]:
    """
    Add/remove badges here. Keep rules simple for demo speed.
    """
    return [
        {
            "id": "streak3",
            "icon": "🔥",
            "title": "On a roll",
            "desc": "3-day low spend streak",
            "rule": lambda ctx: ctx["streak_days"] >= 3,
        },
        {
            "id": "streak7",
            "icon": "🏃",
            "title": "One-week streak",
            "desc": "7-day low spend streak",
            "rule": lambda ctx: ctx["streak_days"] >= 7,
        },
        {
            "id": "saved50",
            "icon": "💸",
            "title": "Pocketed it",
            "desc": "Saved £50 vs last month",
            "rule": lambda ctx: ctx["saved"] >= 50,
        },
        {
            "id": "saved200",
            "icon": "🪙",
            "title": "Big saver",
            "desc": "Saved £200 vs last month",
            "rule": lambda ctx: ctx["saved"] >= 200,
        },
        {
            "id": "noSpendDay",
            "icon": "🧘",
            "title": "No-spend day",
            "desc": "At least 1 day with £0 spending this month",
            "rule": lambda ctx: ctx["no_spend_days"] >= 1,
        },
        {
            "id": "consistency10",
            "icon": "📅",
            "title": "Consistent",
            "desc": "Spent on 10+ days this month",
            "rule": lambda ctx: ctx["active_days"] >= 10,
        },
    ]


def compute_badges(
    streak_days: int,
    saved: float,
    no_spend_days: int,
    active_days: int,
) -> List[Badge]:
    ctx = {
        "streak_days": streak_days,
        "saved": saved,
        "no_spend_days": no_spend_days,
        "active_days": active_days,
    }
    badges: List[Badge] = []
    for b in badge_definitions():
        unlocked = bool(b["rule"](ctx))
        badges.append(
            Badge(
                id=b["id"],
                title=b["title"],
                desc=b["desc"],
                icon=b["icon"],
                unlocked=unlocked,
            )
        )
    return badges


def compute_gamification(
    tx: pd.DataFrame,
    threshold_gbp: float = 10.0,
    today: Optional[date] = None,
    previously_unlocked: Optional[set[str]] = None,
) -> GamificationResult:
    """
    Main entrypoint.
    previously_unlocked:
      - pass a set of badge IDs already unlocked (from session/db)
      - we'll return newly unlocked IDs for a toast/notification
    """
    today = today or _today()
    previously_unlocked = previously_unlocked or set()

    streak_days = low_spend_streak(tx, threshold_gbp=threshold_gbp, today=today)
    this_spend, last_spend, saved = saved_vs_last_month(tx, today=today)
    no_spend, active_days = month_activity(tx, today=today)

    badges = compute_badges(
        streak_days=streak_days,
        saved=saved,
        no_spend_days=no_spend,
        active_days=active_days,
    )

    newly = [b.id for b in badges if b.unlocked and b.id not in previously_unlocked]

    xp = (
        streak_days * 10
        + max(0, int(saved))
        + no_spend * 5
    )
    level = 1 + (xp // 100)
    xp_to_next_level = xp % 100

    return GamificationResult(
        low_spend_streak_days=streak_days,
        low_spend_threshold_gbp=float(threshold_gbp),
        this_month_spend=this_spend,
        last_month_spend=last_spend,
        saved_vs_last_month=saved,
        badges=badges,
        newly_unlocked_badge_ids=newly,
        xp=xp,
        level=level,
        xp_to_next_level=xp_to_next_level,
    )


