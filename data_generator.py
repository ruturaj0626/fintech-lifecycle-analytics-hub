"""
Synthetic fintech user lifecycle generator (12 months).

Business model: credit-line funnel from signup -> KYC -> activation -> first spend,
with post-activation transaction outcomes that mirror payment risk (success, fail, default).
"""

import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# --- Config (first-principles funnel + risk assumptions) ---
RNG = np.random.default_rng(42)
START_DATE = datetime(2025, 1, 1)
MONTHS = 12
DATA_DIR = Path(__file__).parent / "data"
USERS_PER_MONTH = (800, 1200)  # seasonal signup volume band

# Stage conversion: each user progresses sequentially; drop-off is realistic friction
STAGE_PROGRESSION = [
    "Signed Up",
    "KYC Completed",
    "Credit Activated",
    "First Transaction",
]
STAGE_CONVERSION = {
    "Signed Up -> KYC Completed": 0.72,       # KYC friction / abandonment
    "KYC Completed -> Credit Activated": 0.65,  # underwriting + offer acceptance
    "Credit Activated -> First Transaction": 0.58,  # activation inertia
}

CREDIT_LIMIT_RANGE = (500, 15000)
TXN_PER_ACTIVE_USER = (2, 25)
FAIL_RATE = 0.08
DEFAULT_RATE_AFTER_FAIL = 0.35  # failed payments escalate to default


def random_signup_timestamps(n_users: int) -> list[datetime]:
    """Spread signups across 12 months with mild seasonality (Q4 bump)."""
    timestamps = []
    for month_offset in range(MONTHS):
        month_start = START_DATE + pd.DateOffset(months=month_offset)
        month_end = month_start + pd.DateOffset(months=1) - timedelta(seconds=1)
        n = RNG.integers(USERS_PER_MONTH[0], USERS_PER_MONTH[1] + 1)
        # Q4 (months 9-11) gets ~15% more signups
        if month_offset >= 9:
            n = int(n * 1.15)
        days_in_month = (month_end - month_start).days + 1
        day_offsets = RNG.integers(0, days_in_month, size=n)
        second_offsets = RNG.integers(0, 86400, size=n)
        for d, s in zip(day_offsets, second_offsets):
            timestamps.append(month_start + timedelta(days=int(d), seconds=int(s)))
    timestamps.sort()
    return timestamps[:n_users] if n_users else timestamps


def assign_funnel_stage() -> str:
    """Walk the funnel; furthest stage reached is the user's current state."""
    stage_idx = 0
    for from_to, rate in STAGE_CONVERSION.items():
        if RNG.random() < rate:
            stage_idx += 1
        else:
            break
    return STAGE_PROGRESSION[stage_idx]


def assign_credit_limit(funnel_stage: str) -> float | None:
    """Credit limit exists only after activation."""
    if funnel_stage in ("Credit Activated", "First Transaction"):
        base = RNG.lognormal(mean=8.0, sigma=0.55)
        return round(float(np.clip(base, *CREDIT_LIMIT_RANGE)), 2)
    return None


def generate_transactions(users: pd.DataFrame) -> pd.DataFrame:
    """Post-activation spend with success / fail / default outcomes."""
    active = users[users["funnel_stage"].isin(["Credit Activated", "First Transaction"])].copy()
    rows = []

    for _, user in active.iterrows():
        n_txns = int(RNG.integers(TXN_PER_ACTIVE_USER[0], TXN_PER_ACTIVE_USER[1] + 1))
        limit = user["credit_limit"]
        signup = user["signup_timestamp"]
        has_defaulted = False

        for i in range(n_txns):
            # Transactions start 1-45 days after signup, spaced 3-20 days apart
            days_after_signup = int(RNG.integers(1, 46)) + i * int(RNG.integers(3, 21))
            txn_time = signup + timedelta(days=days_after_signup)
            if txn_time > START_DATE + pd.DateOffset(months=MONTHS):
                break

            amount = round(float(RNG.uniform(10, min(limit * 0.4, 2000))), 2)

            if has_defaulted:
                status = "defaulted"
            elif RNG.random() < FAIL_RATE:
                status = "failed" if RNG.random() > DEFAULT_RATE_AFTER_FAIL else "defaulted"
                if status == "defaulted":
                    has_defaulted = True
            else:
                status = "successful"

            rows.append(
                {
                    "transaction_id": str(uuid.uuid4())[:8],
                    "user_id": user["user_id"],
                    "transaction_timestamp": txn_time,
                    "amount": amount,
                    "status": status,
                }
            )

    return pd.DataFrame(rows)


def generate_users() -> pd.DataFrame:
    """Build user-level funnel snapshot over the 12-month window."""
    timestamps = random_signup_timestamps(n_users=0)
    n_users = len(timestamps)

    records = []
    for ts in timestamps:
        stage = assign_funnel_stage()
        records.append(
            {
                "user_id": f"USR-{uuid.uuid4().hex[:8].upper()}",
                "signup_timestamp": ts,
                "funnel_stage": stage,
                "credit_limit": assign_credit_limit(stage),
            }
        )

    return pd.DataFrame(records)


def print_summary(users: pd.DataFrame, transactions: pd.DataFrame) -> None:
    """Terminal-friendly shape + diagnostic snapshot."""
    end = START_DATE + pd.DateOffset(months=MONTHS)
    print("\n" + "=" * 60)
    print("SYNTHETIC FINTECH DATA - 12-MONTH SUMMARY")
    print("=" * 60)
    print(f"Window: {START_DATE.date()} -> {end.date()}")
    print()

    print("--- USERS ---")
    print(f"  Rows:    {len(users):,}")
    print(f"  Columns: {list(users.columns)}")
    print(f"  dtypes:\n{users.dtypes.to_string()}")
    print()
    print("  Funnel stage distribution:")
    stage_counts = users["funnel_stage"].value_counts().sort_index()
    for stage, count in stage_counts.items():
        pct = count / len(users) * 100
        print(f"    {stage:<22} {count:>5,}  ({pct:5.1f}%)")
    print()
    activated = users["credit_limit"].notna().sum()
    print(f"  Users with credit limit: {activated:,}  (avg ${users['credit_limit'].mean():,.0f})")
    print()

    print("--- TRANSACTIONS ---")
    print(f"  Rows:    {len(transactions):,}")
    print(f"  Columns: {list(transactions.columns)}")
    if len(transactions):
        print(f"  dtypes:\n{transactions.dtypes.to_string()}")
        print()
        print("  Status distribution:")
        for status, count in transactions["status"].value_counts().items():
            pct = count / len(transactions) * 100
            print(f"    {status:<12} {count:>6,}  ({pct:5.1f}%)")
        print()
        print(f"  Total volume:     ${transactions['amount'].sum():,.2f}")
        print(f"  Avg txn amount:   ${transactions['amount'].mean():,.2f}")
        print(f"  Unique payers:    {transactions['user_id'].nunique():,}")
    else:
        print("  (no transactions - no activated users)")
    print()

    print("--- DESCRIPTIVE / DIAGNOSTIC / PRESCRIPTIVE ---")
    signed_up_only = stage_counts.get("Signed Up", 0) / len(users) * 100
    activation_rate = (
        stage_counts.get("Credit Activated", 0) + stage_counts.get("First Transaction", 0)
    ) / len(users) * 100
    fail_pct = (
        transactions["status"].isin(["failed", "defaulted"]).mean() * 100
        if len(transactions)
        else 0
    )
    print(f"  Descriptive:  {len(users):,} signups; {activation_rate:.1f}% reach activation.")
    print(f"  Diagnostic:   Signup-only stall ~{signed_up_only:.0f}%; post-txn fail+default ~{fail_pct:.1f}%.")
    print(f"  Prescriptive: Prioritize KYC UX + first-transaction nudges for activated-but-idle users.")
    print("=" * 60 + "\n")


def export_data(users: pd.DataFrame, transactions: pd.DataFrame) -> None:
    """Write CSVs to /data for downstream analysis."""
    DATA_DIR.mkdir(exist_ok=True)
    users_path = DATA_DIR / "users.csv"
    transactions_path = DATA_DIR / "transactions.csv"
    users.to_csv(users_path, index=False)
    transactions.to_csv(transactions_path, index=False)
    print(f"Exported: {users_path}")
    print(f"Exported: {transactions_path}\n")


def main() -> tuple[pd.DataFrame, pd.DataFrame]:
    users = generate_users()
    transactions = generate_transactions(users)
    print_summary(users, transactions)
    export_data(users, transactions)
    return users, transactions

if __name__ == "__main__":
    users_df, transactions_df = main()
