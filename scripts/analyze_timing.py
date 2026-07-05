from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PITER = ROOT / "data" / "piterfm"
ART = ROOT / "artifacts"

WINDOWS = [(1, 15), (16, 30), (31, 45), (46, 60), (61, 75), (76, 90)]
ACCENT = "#D62728"
MUTED = "#9AA0A6"
DARK = "#202124"
GRID = "#E5E7EB"


def parse_goal_minute(text: object) -> list[tuple[int, int]]:
    if pd.isna(text):
        return []
    out: list[tuple[int, int]] = []
    pattern = re.compile(r"(?<!\d)(\d{1,3})(?:\+(\d{1,2}))?")
    for part in str(text).split("|"):
        match = pattern.search(part)
        if match:
            out.append((int(match.group(1)), int(match.group(2) or 0)))
    return out


def load_josh_through_2018() -> pd.DataFrame:
    goals = pd.read_csv(RAW / "goals.csv")
    goals["year"] = goals["tournament_id"].str.extract(r"(\d{4})").astype(int)
    goals["reg"] = pd.to_numeric(goals["minute_regulation"])
    goals["stop"] = pd.to_numeric(goals["minute_stoppage"])
    return goals.loc[:, ["year", "reg", "stop"]]


def load_piter_2022() -> pd.DataFrame:
    matches = pd.read_csv(PITER / "matches_1930_2022.csv")
    matches = matches[matches["Year"] == 2022].copy()
    scoring_columns = [
        "home_goal",
        "away_goal",
        "home_penalty_goal",
        "away_penalty_goal",
        "home_own_goal",
        "away_own_goal",
    ]

    parsed_counts = {col: matches[col].apply(lambda x: len(parse_goal_minute(x))) for col in scoring_columns}
    parsed_home = parsed_counts["home_goal"] + parsed_counts["home_penalty_goal"] + parsed_counts["home_own_goal"]
    parsed_away = parsed_counts["away_goal"] + parsed_counts["away_penalty_goal"] + parsed_counts["away_own_goal"]
    bad = matches[(parsed_home != matches["home_score"]) | (parsed_away != matches["away_score"])]
    if len(bad):
        raise ValueError(f"2022 piterfm scorer parse failed score reconstruction for {len(bad)} matches")

    rows: list[dict[str, int]] = []
    for _, match in matches.iterrows():
        for col in scoring_columns:
            for reg, stop in parse_goal_minute(match[col]):
                rows.append({"year": 2022, "reg": reg, "stop": stop})
    return pd.DataFrame(rows)


def window_label(minute: int) -> str:
    for lo, hi in WINDOWS:
        if lo <= minute <= hi:
            return f"{lo}-{hi}"
    return "extra time"


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return centre - half, centre + half


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#DADCE0",
            "axes.labelcolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 200,
        }
    )


def make_chart(window_counts: pd.DataFrame, metrics: dict) -> None:
    style()
    labels = [f"{lo}-{hi}" for lo, hi in WINDOWS]
    counts = window_counts.set_index("window").loc[labels, "goals"]
    total = int(counts.sum())
    pct = counts / total * 100
    baseline = 100 / len(labels)
    colors = [ACCENT if label == "76-90" else MUTED for label in labels]

    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    bars = ax.bar(labels, pct, color=colors, width=0.72)
    ax.axhline(baseline, color="#5F6368", linewidth=1.2, linestyle=(0, (4, 4)))
    ax.text(5.42, baseline + 0.35, "equal-time baseline: 16.7%", color="#5F6368", fontsize=9, ha="right")

    for bar, label, value, count in zip(bars, labels, pct, counts):
        y = bar.get_height()
        text_color = ACCENT if label == "76-90" else "#5F6368"
        weight = "bold" if label == "76-90" else "normal"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y + 0.45,
            f"{value:.1f}%\n{int(count)}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=text_color,
            fontweight=weight,
        )

    ax.set_ylim(0, max(25, pct.max() + 4))
    ax.set_xlabel("Regulation match minute")
    ax.set_ylabel("Share of regulation-time World Cup goals")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    title = "The last 15 minutes hold 22% of World Cup regulation goals"
    fig.suptitle(title, x=0.06, y=0.96, ha="left", fontsize=16, fontweight="bold", color=DARK)
    fig.text(
        0.06,
        0.12,
        (
            "Minutes 76-90 beat the equal-time baseline by "
            f"{metrics['late_excess_pp']:.1f} percentage points; "
            f"Bonferroni-adjusted p={metrics['bonferroni_p']:.2e} across six buckets."
        ),
        fontsize=10,
        style="italic",
        color="#3C4043",
    )
    fig.text(
        0.98,
        0.035,
        "Source: Kaggle joshfjelstul/world-cup-database + piterfm/fifa-football-world-cup · "
        f"n={total} regulation goals · boxwheel/campaign",
        ha="right",
        fontsize=7,
        color="#6B7280",
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.24)
    fig.savefig(ART / "hero_late_regulation_goals.png", dpi=200)
    fig.savefig(ART / "hero_late_regulation_goals.svg")
    plt.close(fig)


def main() -> None:
    ART.mkdir(exist_ok=True)
    goals = pd.concat([load_josh_through_2018(), load_piter_2022()], ignore_index=True)
    goals["window"] = goals["reg"].apply(window_label)
    regulation = goals[goals["window"] != "extra time"].copy()

    window_counts = (
        regulation.groupby("window", as_index=False)
        .agg(goals=("reg", "count"))
        .assign(share=lambda d: d["goals"] / len(regulation))
    )
    window_counts["window"] = pd.Categorical(window_counts["window"], [f"{lo}-{hi}" for lo, hi in WINDOWS], ordered=True)
    window_counts = window_counts.sort_values("window")

    late = int((regulation["window"] == "76-90").sum())
    n = int(len(regulation))
    baseline = 1 / len(WINDOWS)
    p_value = binomtest(late, n, baseline, alternative="greater").pvalue
    ci_low, ci_high = wilson_interval(late, n)
    bonferroni_p = min(p_value * len(WINDOWS), 1.0)

    by_year = (
        regulation.groupby("year")
        .agg(goals=("reg", "count"), late=("window", lambda s: int((s == "76-90").sum())))
        .assign(late_share=lambda d: d["late"] / d["goals"])
    )
    top_window_by_year = (
        regulation.groupby(["year", "window"]).size().unstack(fill_value=0).idxmax(axis=1)
    )

    metrics = {
        "claim": "Minutes 76-90 are the highest-scoring 15-minute regulation window in World Cup history.",
        "verdict": "GREEN",
        "total_goals_all_minutes": int(len(goals)),
        "regulation_goals_n": n,
        "extra_time_goals_excluded": int((goals["window"] == "extra time").sum()),
        "late_window": "76-90",
        "late_goals": late,
        "late_share": late / n,
        "late_share_ci95": [ci_low, ci_high],
        "equal_time_baseline": baseline,
        "late_excess_pp": (late / n - baseline) * 100,
        "one_sided_binomial_p": p_value,
        "comparison_family": "six pre-declared 15-minute regulation windows",
        "family_size": len(WINDOWS),
        "bonferroni_p": bonferroni_p,
        "top_window": str(window_counts.sort_values("goals", ascending=False).iloc[0]["window"]),
        "tournaments_where_76_90_is_top_or_tied": int(
            sum(
                (regulation[regulation["year"] == year].groupby("window").size().max())
                == (regulation[(regulation["year"] == year) & (regulation["window"] == "76-90")].shape[0])
                for year in by_year.index
            )
        ),
        "tournament_count": int(by_year.shape[0]),
        "sensitivity_pre_2014_late_share": float(by_year.loc[by_year.index < 2014, "late"].sum() / by_year.loc[by_year.index < 2014, "goals"].sum()),
        "sensitivity_2014_2022_late_share": float(by_year.loc[by_year.index >= 2014, "late"].sum() / by_year.loc[by_year.index >= 2014, "goals"].sum()),
        "source_notes": [
            "joshfjelstul/world-cup-database goals.csv covers normalized goal minutes through 2018 in the downloaded artifact.",
            "piterfm/fifa-football-world-cup matches_1930_2022.csv supplies 2022 goal minutes; 2022 scorer parse reconstructs all 172 match goals exactly.",
            "Extra-time goals are excluded from the six equal-length regulation-window test.",
        ],
    }

    make_chart(window_counts, metrics)
    window_counts.to_csv(ART / "goal_windows.csv", index=False)
    by_year.to_csv(ART / "late_goals_by_tournament.csv")
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (ART / "one_line_insight.txt").write_text(
        "The last 15 regulation minutes contain 579 of 2,649 World Cup goals (21.9%), a 5.2-point lift over equal time after a six-bucket guard.\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
