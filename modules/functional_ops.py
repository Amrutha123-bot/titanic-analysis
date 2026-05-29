# =============================================================================
# MODULE: functional_ops.py
# PURPOSE: Demonstrate functional programming on Titanic data.
#          Implements Step 8 of the project specification.
# CONCEPTS: filter(), map(), reduce() from functools,
#           lambda functions, list comprehensions, higher-order functions
# =============================================================================

from functools import reduce
import pandas as pd


def run_functional_programming(df: pd.DataFrame) -> dict:
    """
    Apply filter(), map(), and reduce() from functools on lists
    derived from DataFrame columns.

    Operations:
        A) filter() — fares greater than the median fare
        B) map()    — apply a 10% discount to all fares
        C) reduce() — compute total fare collected
        D) Combined — filter high fares, map to per-person, reduce to total
    """
    print(f"\n{'='*60}")
    print("  STEP 8 — FUNCTIONAL PROGRAMMING")
    print(f"{'='*60}")

    # ── Convert columns to plain Python lists ─────────────────────────────────
    fare_list   = list(df['Fare'].dropna())
    age_list    = list(df['Age'].dropna())
    surv_list   = list(df['Survived'])
    fpp_list    = list(df['FarePerPerson'].dropna())

    median_fare = sorted(fare_list)[len(fare_list) // 2]   # manual median

    results = {}

    # ─────────────────────────────────────────────────────────────────────────
    # A) filter() — keep only fares greater than median
    # ─────────────────────────────────────────────────────────────────────────
    #   filter(function, iterable) applies function to each element and
    #   returns an iterator of elements where function returns True.

    high_fares = list(
        filter(lambda fare: fare > median_fare, fare_list)   # lambda + filter
    )

    print(f"\n  [8a] filter() — fares greater than median (£{median_fare:.2f}):")
    print(f"       Total fares        : {len(fare_list)}")
    print(f"       High fares (>med)  : {len(high_fares)}")
    print(f"       Sample high fares  : {[round(f, 2) for f in high_fares[:8]]}")

    results['high_fares_count'] = len(high_fares)

    # ─────────────────────────────────────────────────────────────────────────
    # B) map() — apply 10% discount to all fares
    # ─────────────────────────────────────────────────────────────────────────
    #   map(function, iterable) applies function to every element and
    #   returns an iterator of transformed values.

    discounted_fares = list(
        map(lambda fare: round(fare * 0.90, 2), fare_list)   # lambda + map
    )

    print(f"\n  [8b] map() — apply 10% discount to all fares:")
    print(f"       Original fares (first 5)   : "
          f"{[round(f, 2) for f in fare_list[:5]]}")
    print(f"       Discounted fares (first 5) : {discounted_fares[:5]}")

    results['discounted_fares_sample'] = discounted_fares[:5]

    # B2) map() — classify passengers as 'Adult' or 'Child'
    age_labels = list(
        map(lambda age: 'Child' if age < 12 else 'Adult', age_list)
    )
    child_count_map = age_labels.count('Child')
    print(f"\n  [8b2] map() — classify ages → 'Adult'/'Child':")
    print(f"        Children identified via map() : {child_count_map}")
    print(f"        Sample labels                 : {age_labels[:10]}")

    results['child_count_via_map'] = child_count_map

    # ─────────────────────────────────────────────────────────────────────────
    # C) reduce() — compute total fare collected
    # ─────────────────────────────────────────────────────────────────────────
    #   reduce(function, iterable) cumulatively applies function to pairs of
    #   elements, reducing the list to a single value.
    #   e.g., reduce(lambda a, b: a + b, [1,2,3]) → ((1+2)+3) → 6

    total_fare = reduce(
        lambda acc, fare: acc + fare,   # accumulate fares
        fare_list
    )

    print(f"\n  [8c] reduce() — total fare revenue collected:")
    print(f"       Total fare (reduce) : £{total_fare:,.2f}")
    print(f"       Pandas sum check    : £{df['Fare'].sum():,.2f}")

    results['total_fare'] = round(total_fare, 2)

    # C2) reduce() — count total survivors
    total_survived = reduce(
        lambda acc, s: acc + s,
        surv_list
    )
    print(f"\n  [8c2] reduce() — total survivors count:")
    print(f"        Via reduce()  : {total_survived}")
    print(f"        Pandas check  : {df['Survived'].sum()}")

    results['total_survived_via_reduce'] = total_survived

    # ─────────────────────────────────────────────────────────────────────────
    # D) Combined pipeline: filter → map → reduce
    # ─────────────────────────────────────────────────────────────────────────
    #   Real-world pipeline: take only high fares → compute per-person share
    #   → total up the "premium" revenue

    premium_revenue = reduce(
        lambda acc, fpp: acc + fpp,
        map(
            lambda fpp: fpp * 1.2,                        # map: add 20% premium
            filter(lambda fpp: fpp > fpp_list[0], fpp_list)  # filter: above baseline
        )
    )

    print(f"\n  [8d] Combined filter → map → reduce pipeline:")
    print(f"       Premium revenue (filtered + 20% uplift) : £{premium_revenue:,.2f}")

    results['premium_revenue'] = round(premium_revenue, 2)

    return results
