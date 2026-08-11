import pandas as pd


def get_barrier_stats(events: pd.DataFrame) -> pd.DataFrame:
    """
    Print and return barrier touch counts and percentages.

    Parameters
    ----------
    events : pd.DataFrame — output of getEvents (must contain 'barrier' column)

    Returns
    -------
    pd.DataFrame — counts and % for pt, sl, t1
    """
    if "barrier" not in events.columns:
        raise ValueError(
            "events must contain a 'barrier' column — use modified getEvents()"
        )

    counts = events["barrier"].value_counts()
    total = len(events)
    labels = {"pt": "Profit-take", "sl": "Stop-loss", "t1": "Vertical (t1)"}

    rows = []
    for key, label in labels.items():
        n = int(counts.get(key, 0))
        rows.append({"barrier": label, "count": n, "pct": round(100 * n / total, 1)})

    stats = pd.DataFrame(rows).set_index("barrier")

    print(f"\nBarrier Touch Statistics  (n = {total})")
    print(f"{'Barrier':<15} {'Count':>8} {'%':>8}")
    print("-" * 33)
    for _, row in stats.iterrows():
        print(f"{row.name:<15} {int(row['count']):>8} {row['pct']:>7.1f}%")
    print("-" * 33)
    print(f"{'Total':<15} {total:>8} {'100.0%':>8}")

    return stats
