# =============================================================================
# MODULE: statistics_calc.py
# PURPOSE: Compute descriptive statistics manually and with pandas.
#          Implements Step 7 of the project specification.
# CONCEPTS: recursion for summation, for-loops, lists, sorting (mode),
#           pandas describe(), groupby, dictionary-based group stats
# =============================================================================

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# RECURSIVE SUMMATION
# ─────────────────────────────────────────────────────────────────────────────

def recursive_sum(lst: list, index: int = 0) -> float:
    if index == len(lst):       # base case — reached end of list
        return 0.0
    return lst[index] + recursive_sum(lst, index + 1)   # recursive step


# ─────────────────────────────────────────────────────────────────────────────
# MANUAL STATISTICS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def manual_stats(series: pd.Series, label: str) -> dict:
    # ── 1. Clean: remove NaN using a for-loop ────────────────────────────────
    clean = []
    for val in series:
        if pd.notnull(val):
            clean.append(float(val))

    n = len(clean)
    if n == 0:
        return {"mean": 0, "median": 0, "mode": 0, "min": 0, "max": 0}

    # ── 2. Min and Max via single for-loop ───────────────────────────────────
    min_val = clean[0]
    max_val = clean[0]
    for val in clean:
        if val < min_val:     # relational <
            min_val = val
        if val > max_val:     # relational >
            max_val = val

    # ── 3. Mean via recursive_sum() ──────────────────────────────────────────
    total    = recursive_sum(clean)       # RECURSIVE call
    mean_val = total / n                  # arithmetic /

    # ── 4. Median: sort then pick middle ─────────────────────────────────────
    sorted_clean = sorted(clean)          # built-in sort (O(n log n))
    mid = n // 2
    if n % 2 == 1:
        median_val = sorted_clean[mid]
    else:
        median_val = (sorted_clean[mid - 1] + sorted_clean[mid]) / 2.0

    # ── 5. Mode: frequency dict via for-loop ─────────────────────────────────
    freq: dict = {}
    for val in clean:
        key = round(val, 1)              # bin to 1 decimal for float mode
        if key in freq:
            freq[key] += 1              # arithmetic +
        else:
            freq[key] = 1

    # Find maximum frequency
    max_freq  = 0
    mode_val  = None
    for k, v in freq.items():
        if v > max_freq:                # relational >
            max_freq = v
            mode_val = k

    return {
        "mean"  : round(mean_val,  4),
        "median": round(median_val, 4),
        "mode"  : mode_val,
        "min"   : round(min_val,   4),
        "max"   : round(max_val,   4),
        "count" : n,
    }


def compute_all_statistics(df: pd.DataFrame) -> dict:
    """
    Compute and display statistics for Age, Fare, FamilySize using both
    manual methods and pandas — then show the comparison.
    """
    print(f"\n{'='*60}")
    print("  STEP 7 — DESCRIPTIVE STATISTICS")
    print(f"{'='*60}")

    columns  = ['Age', 'Fare', 'FamilySize']
    all_stats = {}

    for col in columns:
        print(f"\n  ── {col} ──────────────────────────────────────────")

        # Manual stats
        m = manual_stats(df[col], col)

        # Pandas stats
        p_mean   = round(df[col].mean(),   4)
        p_median = round(df[col].median(), 4)
        p_mode   = round(df[col].mode()[0], 4)
        p_min    = round(df[col].min(),    4)
        p_max    = round(df[col].max(),    4)

        print(f"  {'Stat':<10} {'Manual':>12} {'Pandas':>12} {'Match':>8}")
        print(f"  {'-'*42}")
        for stat, m_val, p_val in [
            ("Mean",   m['mean'],   p_mean),
            ("Median", m['median'], p_median),
            ("Mode",   m['mode'],   p_mode),
            ("Min",    m['min'],    p_min),
            ("Max",    m['max'],    p_max),
        ]:
            match = "✔" if abs(float(m_val) - float(p_val)) < 0.5 else "≈"
            print(f"  {stat:<10} {m_val:>12} {p_val:>12} {match:>8}")

        all_stats[col] = {"manual": m, "pandas": {
            "mean": p_mean, "median": p_median,
            "mode": p_mode, "min": p_min, "max": p_max
        }}

    return all_stats


# ─────────────────────────────────────────────────────────────────────────────
# GROUP STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def group_statistics(df: pd.DataFrame) -> dict:
    """
    Compute grouped statistics using dictionaries and for-loops.

    Groups:
        - By Sex      (male / female)
        - By Pclass   (1 / 2 / 3)
        - By Embarked (S / C / Q)

    For each group, compute:
        - count, survival rate, mean age, mean fare, mean family size
    """
    print("\n  [7b] Grouped Statistics (dict + for-loop)")

    group_results: dict = {}

    for group_col, group_label in [
        ('Sex',      'Sex'),
        ('Pclass',   'Passenger Class'),
        ('Embarked', 'Port of Embarkation'),
    ]:
        print(f"\n  ── Grouped by {group_label}:")
        print(f"  {'Group':<12} {'Count':>7} {'Survival%':>11} "
              f"{'AvgAge':>8} {'AvgFare':>9} {'AvgFamSz':>10}")
        print(f"  {'-'*57}")

        # Get unique group values (excluding NaN)
        unique_vals = [v for v in df[group_col].unique() if pd.notnull(v)]
        unique_vals = sorted(unique_vals, key=str)

        group_results[group_col] = {}

        for g_val in unique_vals:
            # Filter by group using for-loop + relational ==
            subset = []
            for _, row in df.iterrows():
                if str(row[group_col]) == str(g_val):   # relational ==
                    subset.append(row)

            if not subset:
                continue

            count     = len(subset)
            survived  = sum(r['Survived'] for r in subset)   # arithmetic
            avg_age   = sum(r['Age']        for r in subset) / count
            avg_fare  = sum(r['Fare']       for r in subset) / count
            avg_famsz = sum(r['FamilySize'] for r in subset) / count
            surv_rate = survived / count

            group_results[group_col][g_val] = {
                "count"      : count,
                "survived"   : survived,
                "surv_rate"  : round(surv_rate, 4),
                "avg_age"    : round(avg_age,   2),
                "avg_fare"   : round(avg_fare,  2),
                "avg_famsz"  : round(avg_famsz, 2),
            }

            print(f"  {str(g_val):<12} {count:>7} {surv_rate:>10.1%} "
                  f"{avg_age:>8.1f} {avg_fare:>9.2f} {avg_famsz:>10.2f}")

    return group_results
