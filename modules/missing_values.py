# =============================================================================
# MODULE: missing_values.py
# PURPOSE: Detect and impute missing values using manual loops and pandas.
#          Implements Step 3 of the project specification.
# CONCEPTS: isnull(), manual loops, if-elif-else, median computation,
#           dictionary-based per-class medians, zero-fare treatment
# =============================================================================

import pandas as pd


# ── Helper: compute median from a list WITHOUT using pandas/numpy ─────────────

def _manual_median(values: list) -> float:
    """
    Compute the median of a list of numeric values using pure Python.

    Algorithm:
        1. Remove None / NaN entries.
        2. Sort the cleaned list.
        3. Return middle element (odd length) or average of two middles (even).

    Parameters
    ----------
    values : list   — raw list that may contain None or float('nan')

    Returns
    -------
    float — the median, or 0.0 if the list is empty after cleaning.
    """
    # Filter out None and NaN using a for-loop and isinstance check
    clean = []
    for v in values:
        if v is not None:
            try:
                f = float(v)
                if f == f:          # NaN check: NaN != NaN in IEEE 754
                    clean.append(f)
            except (TypeError, ValueError):
                pass                # skip non-numeric garbage

    if not clean:
        return 0.0

    clean.sort()
    n = len(clean)
    mid = n // 2

    if n % 2 == 1:
        return clean[mid]           # odd length → exact middle
    else:
        return (clean[mid - 1] + clean[mid]) / 2.0   # even → average pair


# ── Step 3a: Identify missing values ─────────────────────────────────────────

def identify_missing_values(df: pd.DataFrame) -> dict:
    """
    Identify missing values across all columns using two approaches:
        A) pandas  isnull().sum()
        B) manual  for-loop counting None / NaN

    Returns
    -------
    dict  {column_name: {"pandas_count": int, "manual_count": int}}
    """
    print(f"\n{'='*60}")
    print("  STEP 3 — MISSING VALUE ANALYSIS & IMPUTATION")
    print(f"{'='*60}")

    # ── Approach A: pandas ───────────────────────────────────────────────────
    pandas_missing = df.isnull().sum()

    # ── Approach B: manual for-loop ──────────────────────────────────────────
    manual_missing: dict = {}
    for col in df.columns:
        count = 0
        for val in df[col]:
            # Check for Python None OR float NaN
            if val is None:
                count += 1
            else:
                try:
                    if float(val) != float(val):   # NaN check
                        count += 1
                except (TypeError, ValueError):
                    pass
        manual_missing[col] = count

    print("\n  [3a] Missing value report (pandas vs manual loop):")
    print(f"  {'Column':<15} {'Pandas':>10} {'Manual':>10} {'Match':>8}")
    print(f"  {'-'*43}")

    summary = {}
    for col in df.columns:
        p_count = int(pandas_missing[col])
        m_count = manual_missing[col]
        match   = "✔" if p_count == m_count else "✘"
        print(f"  {col:<15} {p_count:>10} {m_count:>10} {match:>8}")
        summary[col] = {"pandas_count": p_count, "manual_count": m_count}

    print(f"\n  → Total cells missing: "
          f"{int(pandas_missing.sum()):,} / {df.size:,}")

    return summary


# ── Step 3b: Compute per-class medians manually ───────────────────────────────

def compute_class_medians(df: pd.DataFrame) -> dict:
    """
    Manually compute the median Age for each Pclass (1, 2, 3)
    WITHOUT using pandas groupby or median().

    Uses nested for-loops and the helper _manual_median().

    Returns
    -------
    dict  {1: float, 2: float, 3: float}
    """
    class_age_buckets: dict = {1: [], 2: [], 3: []}

    # Single pass: bucket each non-null age by its class
    for idx, row in df.iterrows():
        pclass = row['Pclass']
        age    = row['Age']
        if pclass in class_age_buckets:
            class_age_buckets[pclass].append(age)   # include None; filtered later

    medians = {}
    for cls, ages in class_age_buckets.items():
        medians[cls] = _manual_median(ages)

    print("\n  [3b] Manually computed median Age by Pclass:")
    for cls, med in medians.items():
        count = len([a for a in class_age_buckets[cls]
                     if a is not None and str(a) != 'nan'])
        print(f"       Pclass {cls}: median = {med:.2f}  "
              f"(from {count} non-null values)")

    return medians


# ── Step 3c: Impute missing ages using if-elif-else ───────────────────────────

def impute_ages(df: pd.DataFrame, class_medians: dict) -> pd.DataFrame:
    """
    Fill missing Age values with the median age of the passenger's class.

    Uses an explicit for-loop with if-elif-else to demonstrate conditional
    control flow rather than pandas fillna() alone.

    Parameters
    ----------
    df            : pd.DataFrame
    class_medians : dict {1: float, 2: float, 3: float}

    Returns
    -------
    pd.DataFrame  — a copy with Age fully imputed
    """
    df = df.copy()

    imputed_count = 0
    for idx, row in df.iterrows():
        if pd.isnull(row['Age']):                     # identify missing age
            pclass = row['Pclass']
            # if-elif-else selecting the correct class median
            if pclass == 1:
                fill_val = class_medians[1]
            elif pclass == 2:
                fill_val = class_medians[2]
            else:                                     # pclass == 3
                fill_val = class_medians[3]

            df.at[idx, 'Age'] = fill_val
            imputed_count += 1

    print(f"\n  [3c] Age imputation complete: "
          f"{imputed_count} values filled using per-class median.")
    print(f"       Remaining null ages: {df['Age'].isnull().sum()}")

    return df


# ── Step 3d: Treat zero or invalid fares as missing ──────────────────────────

def fix_invalid_fares(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace zero or negative Fare values with the overall median fare.

    Zero fares are treated as invalid / missing entries.
    Median is computed manually using _manual_median().
    """
    df = df.copy()

    # Collect valid (positive) fares for median calculation
    valid_fares = [row['Fare'] for _, row in df.iterrows()
                   if pd.notnull(row['Fare']) and row['Fare'] > 0]
    median_fare = _manual_median(valid_fares)

    zero_count = 0
    for idx, row in df.iterrows():
        # Relational operator: Fare <= 0 or null → treat as missing
        if pd.isnull(row['Fare']) or row['Fare'] <= 0:
            df.at[idx, 'Fare'] = median_fare
            zero_count += 1

    print(f"\n  [3d] Zero/invalid fares fixed: {zero_count} entries replaced "
          f"with median fare = £{median_fare:.2f}")

    return df
