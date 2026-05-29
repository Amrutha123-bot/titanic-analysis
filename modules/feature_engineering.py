# =============================================================================
# MODULE: feature_engineering.py
# PURPOSE: Create new derived columns from the existing dataset.
#          Implements Step 4 of the project specification.
# CONCEPTS: arithmetic operators (+, /), try-except inside loop (ZeroDivisionError),
#           relational operator (Age < 12), conditional logic for SurvivalRate,
#           pandas column assignment, for-loops with enumerate()
# =============================================================================

import pandas as pd


def add_family_size(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create FamilySize column using arithmetic operators.

    Formula: FamilySize = SibSp + Parch + 1
        - SibSp  : number of siblings / spouses aboard
        - Parch  : number of parents / children aboard
        - +1     : counts the passenger themselves

    This is a straightforward vectorised addition (arithmetic operator +).
    """
    # Vectorised arithmetic using pandas column operators
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1   # arithmetic: +

    print(f"\n{'='*60}")
    print("  STEP 4 — FEATURE ENGINEERING")
    print(f"{'='*60}")
    print("\n  [4a] FamilySize = SibSp + Parch + 1  (arithmetic +)")
    print(f"       Min FamilySize : {df['FamilySize'].min()}")
    print(f"       Max FamilySize : {df['FamilySize'].max()}")
    print(f"       Mean FamilySize: {df['FamilySize'].mean():.3f}")

    return df


def add_fare_per_person(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create FarePerPerson column using division with try-except inside a loop.

    Formula: FarePerPerson = Fare / FamilySize

    A try-except block inside the for-loop catches ZeroDivisionError
    (defensive coding — though FamilySize is always ≥1 by construction,
    this pattern is required by the specification and is good practice).
    """
    fare_per_person = []
    zero_div_count  = 0

    for idx, row in df.iterrows():
        try:
            # Arithmetic division operator /
            fpp = row['Fare'] / row['FamilySize']
            fare_per_person.append(round(fpp, 4))

        except ZeroDivisionError:
            # Safety net: FamilySize should never be 0, but handle it anyway
            zero_div_count += 1
            fare_per_person.append(0.0)

        except TypeError:
            # If Fare or FamilySize is somehow non-numeric
            fare_per_person.append(0.0)

    df['FarePerPerson'] = fare_per_person

    print("\n  [4b] FarePerPerson = Fare / FamilySize  "
          "(division with try-except in loop)")
    print(f"       ZeroDivision errors caught  : {zero_div_count}")
    print(f"       Mean FarePerPerson          : £{df['FarePerPerson'].mean():.2f}")
    print(f"       Median FarePerPerson        : £{df['FarePerPerson'].median():.2f}")

    return df


def add_is_child(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create boolean IsChild column using a relational operator.

    IsChild = True  if Age < 12  (relational operator <)
            = False otherwise
    """
    # Relational operator < applied element-wise
    df['IsChild'] = df['Age'] < 12    # relational: <

    child_count = df['IsChild'].sum()
    print(f"\n  [4c] IsChild = (Age < 12)  (relational operator <)")
    print(f"       Number of children (Age < 12): {child_count}")
    print(f"       Children survival rate       : "
          f"{df[df['IsChild']]['Survived'].mean():.1%}")

    return df


def add_survival_rate_per_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and append SurvivalRate per Pclass group using conditional logic
    and a dictionary lookup.

    Process:
        1. For each unique Pclass, compute survival rate using a for-loop.
        2. Store rates in a dict.
        3. Map each passenger's Pclass to the corresponding group rate.
    """
    # ── Compute per-class survival rate via for-loop ─────────────────────────
    class_survival: dict = {}
    for pclass in [1, 2, 3]:
        class_passengers = []
        for _, row in df.iterrows():
            if row['Pclass'] == pclass:          # relational ==
                class_passengers.append(row['Survived'])

        if len(class_passengers) > 0:
            rate = sum(class_passengers) / len(class_passengers)   # arithmetic
        else:
            rate = 0.0

        class_survival[pclass] = round(rate, 4)

    # ── Map rate back onto the DataFrame ─────────────────────────────────────
    df['ClassSurvivalRate'] = df['Pclass'].map(class_survival)

    print("\n  [4d] ClassSurvivalRate per Pclass  (conditional + dict lookup)")
    for cls, rate in class_survival.items():
        n = (df['Pclass'] == cls).sum()
        print(f"       Pclass {cls}: survival rate = {rate:.1%}  ({n} passengers)")

    return df
