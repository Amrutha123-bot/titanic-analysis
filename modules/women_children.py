# =============================================================================
# MODULE: women_children.py
# PURPOSE: Apply the "Women & Children First" filter and compare survival rates.
#          Implements Step 5 of the project specification.
# CONCEPTS: logical operators (and, or), relational operators (==, <),
#           pandas boolean filtering, for-loop manual filter,
#           bitwise operators (& and |) for pandas boolean Series
# =============================================================================

import pandas as pd


def filter_women_and_children_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter passengers where Sex == 'female' OR Age < 12 using pandas
    boolean indexing with BITWISE operators (& and |).

    Note: In pandas, Python's 'and'/'or' do not work element-wise on Series;
    we must use the bitwise operators & (AND) and | (OR) with parentheses.
    """
    # Bitwise OR (|) combines two boolean Series element-wise
    mask_wc = (df['Sex'] == 'female') | (df['Age'] < 12)   # bitwise |

    df_wc  = df[mask_wc]      # women & children
    df_oth = df[~mask_wc]     # complement: men 12+

    print(f"\n{'='*60}")
    print("  STEP 5 — WOMEN & CHILDREN FIRST ANALYSIS")
    print(f"{'='*60}")
    print("\n  [5a] Pandas filter: (Sex=='female') | (Age < 12)")
    print(f"       Women & children count : {len(df_wc)}")
    print(f"       Others (men 12+) count : {len(df_oth)}")

    return df_wc, df_oth


def filter_women_and_children_loop(df: pd.DataFrame) -> tuple:
    wc_indices  = []   # women & children
    oth_indices = []   # others

    for idx, row in df.iterrows():
        is_female = (row['Sex'] == 'female')         # relational ==
        is_child  = (row['Age'] < 12)                # relational <

        # Python logical OR for scalar per-row check
        if is_female or is_child:                    # logical OR
            wc_indices.append(idx)
        else:
            oth_indices.append(idx)

    print("\n  [5b] Manual for-loop filter (logical 'or' per row):")
    print(f"       Women & children (loop) : {len(wc_indices)}")
    print(f"       Others (loop)           : {len(oth_indices)}")

    return wc_indices, oth_indices


def compare_survival_rates(df: pd.DataFrame,
                            df_wc: pd.DataFrame,
                            df_oth: pd.DataFrame) -> dict:
    """
    Compare survival rates between the women & children group and others.

    Also demonstrates bitwise AND (&) to create compound flags.

    Parameters
    ----------
    df     : full DataFrame
    df_wc  : women & children subset
    df_oth : others subset

    Returns
    -------
    dict with survival rate metrics
    """
    # ── Survival rates via pandas ─────────────────────────────────────────────
    rate_wc  = df_wc['Survived'].mean()
    rate_oth = df_oth['Survived'].mean()

    # ── Bitwise AND (&) flag: female AND survived ─────────────────────────────
    female_and_survived = ((df['Sex'] == 'female') & (df['Survived'] == 1))
    child_and_survived  = ((df['Age'] < 12)        & (df['Survived'] == 1))

    print("\n  [5c] Survival rate comparison:")
    print(f"       Women & children survival rate : {rate_wc:.1%}")
    print(f"       Others (men 12+) survival rate : {rate_oth:.1%}")
    print(f"       Advantage factor               : "
          f"{rate_wc / rate_oth:.2f}× more likely to survive")
    print(f"\n       [Bitwise &] Female AND Survived count : "
          f"{female_and_survived.sum()}")
    print(f"       [Bitwise &] Child  AND Survived count : "
          f"{child_and_survived.sum()}")

    # ── Manual loop comparison ────────────────────────────────────────────────
    wc_survived  = 0
    wc_total     = 0
    oth_survived = 0
    oth_total    = 0

    for _, row in df.iterrows():
        is_female = (row['Sex'] == 'female')
        is_child  = (row['Age'] < 12)
        survived  = (row['Survived'] == 1)

        if is_female or is_child:           # logical OR
            wc_total += 1
            if survived:                    # logical AND (implicit)
                wc_survived += 1
        else:
            oth_total += 1
            if survived:
                oth_survived += 1

    loop_rate_wc  = wc_survived  / wc_total  if wc_total  else 0
    loop_rate_oth = oth_survived / oth_total if oth_total else 0

    print(f"\n  [5d] Manual loop confirmation:")
    print(f"       WC  survived {wc_survived}/{wc_total}  "
          f"= {loop_rate_wc:.1%}")
    print(f"       Oth survived {oth_survived}/{oth_total} "
          f"= {loop_rate_oth:.1%}")

    return {
        "wc_survival_rate" : rate_wc,
        "oth_survival_rate": rate_oth,
        "wc_count"         : len(df_wc),
        "oth_count"        : len(df_oth),
    }
