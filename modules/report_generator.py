# =============================================================================
# MODULE: report_generator.py
# PURPOSE: Generate and save the final analysis report as a .txt file.
#          Implements Step 9 of the project specification.
# CONCEPTS: file write operations (open/write/close), try-except for I/O,
#           string formatting, context manager (with statement)
# =============================================================================

import pandas as pd
from datetime import datetime
import os


def generate_report(df: pd.DataFrame,
                    missing_summary: dict,
                    group_stats: dict,
                    wc_comparison: dict,
                    sample_comparison: dict,
                    all_stats: dict,
                    functional_results: dict,
                    output_path: str) -> bool:
    """
    Write a comprehensive analysis report to a .txt file.

    Uses try-except around all file I/O operations to gracefully handle:
        - PermissionError   : cannot write to the output directory
        - OSError           : disk full or invalid path
        - Exception         : any other unexpected error

    Parameters
    ----------
    df               : the fully cleaned DataFrame
    missing_summary  : from missing_values.identify_missing_values()
    group_stats      : from statistics_calc.group_statistics()
    wc_comparison    : from women_children.compare_survival_rates()
    sample_comparison: from sampling.compare_sampled_groups()
    all_stats        : from statistics_calc.compute_all_statistics()
    functional_results: from functional_ops.run_functional_programming()
    output_path      : file path for the .txt report

    Returns
    -------
    bool — True if write succeeded, False otherwise
    """
    print(f"\n{'='*60}")
    print("  STEP 9 — GENERATING FINAL REPORT")
    print(f"{'='*60}")

    # ── Build the report string ───────────────────────────────────────────────
    sep  = "=" * 70
    sep2 = "-" * 70
    now  = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    lines = []
    a = lines.append   # shorthand

    a(sep)
    a("        TITANIC SURVIVAL — COMPLETE STATISTICAL ANALYSIS REPORT")
    a(sep)
    a(f"  Generated   : {now}")
    a(f"  Dataset     : titanic.csv  ({df.shape[0]} rows × {df.shape[1]} columns)")
    a(f"  Author      : Student Submission")
    a(sep)

    # ── Section 1: Dataset Overview ──────────────────────────────────────────
    a("\n[SECTION 1]  DATASET OVERVIEW")
    a(sep2)
    a(f"  Total passengers  : {df.shape[0]:,}")
    a(f"  Total features    : {df.shape[1]}")
    a(f"  Survivors         : {df['Survived'].sum()} "
      f"({df['Survived'].mean():.1%})")
    a(f"  Non-survivors     : {(df['Survived'] == 0).sum()} "
      f"({1 - df['Survived'].mean():.1%})")
    a(f"\n  Column names:")
    for col in df.columns:
        dtype = str(df[col].dtype)
        a(f"      {col:<20}  dtype: {dtype}")

    # ── Section 2: Missing Value Summary ─────────────────────────────────────
    a(f"\n[SECTION 2]  MISSING VALUE ANALYSIS")
    a(sep2)
    a(f"  {'Column':<18} {'Missing Count':>14} {'Missing %':>12}")
    a(f"  {'-'*44}")
    for col, info in missing_summary.items():
        count  = info['pandas_count']
        pct    = count / df.shape[0] * 100
        a(f"  {col:<18} {count:>14} {pct:>11.1f}%")
    a(f"\n  Age imputation method: Median per Pclass (manual loop with if-elif-else)")

    # ── Section 3: Descriptive Statistics ────────────────────────────────────
    a(f"\n[SECTION 3]  DESCRIPTIVE STATISTICS (MANUAL vs PANDAS)")
    a(sep2)
    for col, stats in all_stats.items():
        m = stats['manual']
        p = stats['pandas']
        a(f"\n  {col}:")
        a(f"    {'Stat':<10} {'Manual':>12} {'Pandas':>12}")
        a(f"    {'-'*34}")
        for stat in ['mean', 'median', 'mode', 'min', 'max']:
            a(f"    {stat:<10} {str(m[stat]):>12} {str(p[stat]):>12}")

    # ── Section 4: Group Statistics ──────────────────────────────────────────
    a(f"\n[SECTION 4]  GROUP-LEVEL STATISTICS")
    a(sep2)
    for grp_col, grp_data in group_stats.items():
        a(f"\n  Grouped by {grp_col}:")
        a(f"  {'Value':<12} {'Count':>7} {'Survival%':>11} "
          f"{'AvgAge':>8} {'AvgFare':>9}")
        a(f"  {'-'*47}")
        for val, info in grp_data.items():
            a(f"  {str(val):<12} {info['count']:>7} "
              f"{info['surv_rate']:>10.1%} "
              f"{info['avg_age']:>8.1f} {info['avg_fare']:>9.2f}")

    # ── Section 5: Women & Children First ────────────────────────────────────
    a(f"\n[SECTION 5]  WOMEN & CHILDREN FIRST ANALYSIS")
    a(sep2)
    a(f"  Filter: Sex == 'female'  OR  Age < 12")
    a(f"  Women & children count        : {wc_comparison['wc_count']}")
    a(f"  Others (men 12+) count        : {wc_comparison['oth_count']}")
    a(f"  Women & children survival rate: "
      f"{wc_comparison['wc_survival_rate']:.1%}")
    a(f"  Others survival rate          : "
      f"{wc_comparison['oth_survival_rate']:.1%}")
    advantage = (wc_comparison['wc_survival_rate'] /
                 max(wc_comparison['oth_survival_rate'], 0.001))
    a(f"  Survival advantage factor     : {advantage:.2f}×")
    a(f"\n  INTERPRETATION:")
    a(f"  The 'Women & Children First' maritime protocol is clearly reflected")
    a(f"  in the data. Women and children were {advantage:.1f}× more likely to")
    a(f"  survive than adult male passengers.")

    # ── Section 6: Random Sampling Comparison ────────────────────────────────
    a(f"\n[SECTION 6]  RANDOM SAMPLING: 50 SURVIVORS vs 50 NON-SURVIVORS")
    a(sep2)
    a(f"  {'Metric':<20} {'Survivors':>12} {'Non-Survivors':>15} {'Diff':>10}")
    a(f"  {'-'*57}")
    for metric, info in sample_comparison.items():
        a(f"  {metric:<20} {info['survivor_avg']:>12.3f} "
          f"{info['non_survivor_avg']:>15.3f} "
          f"{info['difference']:>+10.3f}")

    # ── Section 7: Functional Programming Results ─────────────────────────────
    a(f"\n[SECTION 7]  FUNCTIONAL PROGRAMMING RESULTS")
    a(sep2)
    a(f"  filter() — fares > median     : "
      f"{functional_results.get('high_fares_count', 'N/A')} passengers")
    a(f"  map()    — children classified: "
      f"{functional_results.get('child_count_via_map', 'N/A')} children found")
    a(f"  reduce() — total fare revenue : "
      f"£{functional_results.get('total_fare', 0):,.2f}")
    a(f"  reduce() — survivors count    : "
      f"{functional_results.get('total_survived_via_reduce', 'N/A')}")
    a(f"  Pipeline — premium revenue    : "
      f"£{functional_results.get('premium_revenue', 0):,.2f}")

    # ── Section 8: Key Findings & Conclusions ─────────────────────────────────
    a(f"\n[SECTION 8]  KEY FINDINGS & CONCLUSIONS")
    a(sep2)
    surv_rate    = df['Survived'].mean()
    female_sr    = df[df['Sex']=='female']['Survived'].mean()
    male_sr      = df[df['Sex']=='male']['Survived'].mean()
    p1_sr        = df[df['Pclass']==1]['Survived'].mean()
    p2_sr        = df[df['Pclass']==2]['Survived'].mean()
    p3_sr        = df[df['Pclass']==3]['Survived'].mean()
    child_sr     = df[df['IsChild']==True]['Survived'].mean()

    a(f"  1. Overall survival rate        : {surv_rate:.1%}")
    a(f"  2. Female survival rate         : {female_sr:.1%}")
    a(f"  3. Male survival rate           : {male_sr:.1%}")
    a(f"  4. First-class survival rate    : {p1_sr:.1%}")
    a(f"  5. Second-class survival rate   : {p2_sr:.1%}")
    a(f"  6. Third-class survival rate    : {p3_sr:.1%}")
    a(f"  7. Children (<12) survival rate : {child_sr:.1%}")
    a(f"\n  CONCLUSION:")
    a(f"  Survival on the Titanic was strongly influenced by three factors:")
    a(f"  (a) Gender — females had a dramatically higher survival rate")
    a(f"      ({female_sr:.1%}) vs males ({male_sr:.1%})")
    a(f"  (b) Passenger class — wealthier classes (Pclass 1 & 2) had")
    a(f"      better access to lifeboats")
    a(f"  (c) Age — children were prioritised in the evacuation protocol")

    # ── Section 9: Concepts Used ──────────────────────────────────────────────
    a(f"\n[SECTION 9]  PYTHON CONCEPTS DEMONSTRATED")
    a(sep2)
    concepts = [
        ("Step 1", "try-except (FileNotFoundError, PermissionError, EmptyDataError)"),
        ("Step 2", "df.head(), df.tail(), df.info(), for-loops, relational & logical operators"),
        ("Step 3", "isnull(), manual loops, if-elif-else, _manual_median(), per-class imputation"),
        ("Step 4", "Arithmetic operators (+,/), try-except in loop, relational < , dict mapping"),
        ("Step 5", "Logical operators (and, or), bitwise operators (| & ~), for-loop filter"),
        ("Step 6", "random.seed(), random.sample(), list storage, manual average, for-loop display"),
        ("Step 7", "Recursion (recursive_sum), sorting, dict-based group stats, pandas describe()"),
        ("Step 8", "filter(), map(), reduce() from functools, lambda functions, chained pipeline"),
        ("Step 9", "File I/O with try-except, context manager (with open), string formatting"),
    ]
    for step, desc in concepts:
        a(f"  {step:<10} : {desc}")

    a(f"\n{sep}")
    a(f"  END OF REPORT — Generated by Titanic Statistical Analysis Program")
    a(sep)

    # ── Write report to file ──────────────────────────────────────────────────
    report_text = "\n".join(lines)

    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Use context manager (with) for safe file handling
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(f"\n  ✔  Report saved successfully to:")
        print(f"     {os.path.abspath(output_path)}")
        print(f"     Size: {os.path.getsize(output_path):,} bytes")
        return True

    except PermissionError:
        print(f"\n  ✘  PermissionError — cannot write to '{output_path}'.")
        print(f"     → Check directory write permissions.")
        return False

    except OSError as oe:
        print(f"\n  ✘  OSError — {oe}")
        print(f"     → Disk may be full or path invalid.")
        return False

    except Exception as ex:
        print(f"\n  ✘  Unexpected error writing report: {ex}")
        return False
