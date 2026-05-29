# =============================================================================
# MODULE: data_explorer.py
# PURPOSE: Display dataset previews and explore rows using loops and operators.
#          Implements Step 2 of the project specification.
# CONCEPTS: df.head(), df.tail(), df.info(), for-loops, relational operators,
#           logical operators (and / or), enumerate()
# =============================================================================

import pandas as pd


def display_overview(df: pd.DataFrame) -> None:
    """
    Print the first 10 rows, last 5 rows, and DataFrame info.

    Parameters
    ----------
    df : pd.DataFrame  — the raw Titanic dataset
    """
    print(f"\n{'='*60}")
    print("  STEP 2 — DATA EXPLORATION")
    print(f"{'='*60}")

    # ── First 10 rows ────────────────────────────────────────────────────────
    print("\n  [2a] First 10 rows (df.head(10)):")
    print(df.head(10).to_string(index=True))

    # ── Last 5 rows ──────────────────────────────────────────────────────────
    print("\n  [2b] Last 5 rows (df.tail(5)):")
    print(df.tail(5).to_string(index=True))

    # ── DataFrame info ───────────────────────────────────────────────────────
    print("\n  [2c] DataFrame Info (df.info()):")
    df.info()

    # ── Shape and column names ───────────────────────────────────────────────
    print(f"\n  Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
    print("  Columns:", list(df.columns))


def explore_with_loops(df: pd.DataFrame) -> None:
    """
    Use for-loops with relational (>, ==, !=) and logical (and / or)
    operators to filter and display specific passenger subsets.

    Demonstrates:
        - Relational operator  :  Age > 60
        - Relational operator  :  Pclass == 1
        - Logical OR           :  age > 60 OR first class
        - Logical AND          :  female AND survived
    """
    print("\n  [2d] Passengers older than 60 (relational: Age > 60):")
    count_old = 0
    for idx, row in df.iterrows():
        # Relational operator: check if age is not missing AND greater than 60
        if pd.notnull(row['Age']) and row['Age'] > 60:
            print(f"       Row {idx:>4} | "
                  f"Name: {row['Name'][:30]:<30} | "
                  f"Age: {row['Age']:>5} | "
                  f"Pclass: {row['Pclass']} | "
                  f"Survived: {row['Survived']}")
            count_old += 1
    print(f"       → Total passengers older than 60: {count_old}")

    print("\n  [2e] First-class passengers (relational: Pclass == 1):")
    count_first = 0
    for idx, row in df.iterrows():
        if row['Pclass'] == 1:          # relational equality operator
            count_first += 1
    print(f"       → Total first-class passengers: {count_first}")

    print("\n  [2f] Passengers older than 60 OR in first class "
          "(logical OR across columns):")
    count_or = 0
    for idx, row in df.iterrows():
        age_ok   = pd.notnull(row['Age']) and row['Age'] > 60   # relational + and
        class_ok = row['Pclass'] == 1                           # relational ==
        if age_ok or class_ok:                                  # logical OR
            count_or += 1
    print(f"       → Combined (Age>60 OR Pclass==1) count: {count_or}")

    print("\n  [2g] Female survivors "
          "(logical AND: Sex=='female' AND Survived==1):")
    female_survivors = []
    for idx, row in df.iterrows():
        # Logical AND combining two relational comparisons
        if row['Sex'] == 'female' and row['Survived'] == 1:
            female_survivors.append(idx)
    print(f"       → Female survivors: {len(female_survivors)}")
    print(f"       Sample indices    : {female_survivors[:10]}")

    print("\n  [2h] Third-class male non-survivors "
          "(compound relational + logical):")
    third_male_dead = 0
    for idx, row in df.iterrows():
        # Three conditions joined with AND
        if row['Pclass'] == 3 and row['Sex'] == 'male' and row['Survived'] == 0:
            third_male_dead += 1
    print(f"       → 3rd-class male non-survivors: {third_male_dead}")
