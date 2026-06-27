"""
Funnel conversion analysis from synthetic user logs.

Loads users.csv and computes stage-to-stage volume, conversion, and drop-off.
Each user's funnel_stage is their furthest reached step in the linear progression.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
USERS_FILE = DATA_DIR / "users.csv"

STAGES = [
    "Signed Up",
    "KYC Completed",
    "Credit Activated",
    "First Transaction",
]


def load_users() -> pd.DataFrame:
    users = pd.read_csv(USERS_FILE, parse_dates=["signup_timestamp"])
    unknown = set(users["funnel_stage"].unique()) - set(STAGES)
    if unknown:
        raise ValueError(f"Unexpected funnel stages in data: {unknown}")
    return users


def stage_reached_mask(users: pd.DataFrame, stage: str) -> pd.Series:
    """True if user reached at least this stage (furthest-stage snapshot logic)."""
    stage_idx = STAGES.index(stage)
    user_idx = users["funnel_stage"].map(STAGES.index)
    return user_idx >= stage_idx


def build_funnel_table(users: pd.DataFrame) -> pd.DataFrame:
    """
    For each step, count who entered (reached prior stage) vs who advanced.
    Drop-off = entered minus advanced at that transition.
    """
    rows = []
    total = len(users)

    for i in range(len(STAGES) - 1):
        from_stage = STAGES[i]
        to_stage = STAGES[i + 1]

        entered = stage_reached_mask(users, from_stage).sum()
        advanced = stage_reached_mask(users, to_stage).sum()
        dropped = entered - advanced
        conversion_pct = (advanced / entered * 100) if entered else 0.0
        dropoff_pct = (dropped / entered * 100) if entered else 0.0

        rows.append(
            {
                "step": f"{from_stage} -> {to_stage}",
                "entered": entered,
                "advanced": advanced,
                "dropped": dropped,
                "conversion_pct": conversion_pct,
                "dropoff_pct": dropoff_pct,
            }
        )

    # Anchor row: all signups enter the funnel
    rows.insert(
        0,
        {
            "step": "Total Signups",
            "entered": total,
            "advanced": total,
            "dropped": 0,
            "conversion_pct": 100.0,
            "dropoff_pct": 0.0,
        },
    )

    return pd.DataFrame(rows)


def print_funnel_table(funnel: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("FUNNEL CONVERSION ANALYSIS")
    print("=" * 78)
    print(f"Source: {USERS_FILE}")
    print()

    header = (
        f"{'Step':<35} {'Entered':>10} {'Advanced':>10} "
        f"{'Dropped':>10} {'Conv %':>9} {'Drop-off %':>11}"
    )
    print(header)
    print("-" * len(header))

    for _, row in funnel.iterrows():
        if row["step"] == "Total Signups":
            print(
                f"{row['step']:<35} {row['entered']:>10,} "
                f"{'--':>10} {'--':>10} {'--':>9} {'--':>11}"
            )
            continue
        print(
            f"{row['step']:<35} {row['entered']:>10,} {row['advanced']:>10,} "
            f"{row['dropped']:>10,} {row['conversion_pct']:>8.1f}% "
            f"{row['dropoff_pct']:>10.1f}%"
        )

    print("-" * len(header))

    final_reached = funnel.iloc[-1]["advanced"]
    overall_conv = final_reached / funnel.iloc[0]["entered"] * 100
    print(
        f"\nOverall signup-to-first-transaction: "
        f"{final_reached:,} / {funnel.iloc[0]['entered']:,} = {overall_conv:.1f}%"
    )
    print("=" * 78 + "\n")


def main() -> pd.DataFrame:
    users = load_users()
    funnel = build_funnel_table(users)
    print_funnel_table(funnel)
    return funnel


if __name__ == "__main__":
    main()
