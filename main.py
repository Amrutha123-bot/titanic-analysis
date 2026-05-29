import os
import sys

# ── Path configuration ────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "titanic.csv")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
REPORT_PATH = os.path.join(OUTPUT_DIR, "titanic_analysis_report.txt")

# ── Add modules/ to path and import ──────────────────────────────────────────
sys.path.insert(0, BASE_DIR)

from modules.data_loader        import load_titanic_data, get_file_info
from modules.data_explorer      import display_overview, explore_with_loops
from modules.missing_values     import (identify_missing_values,
                                        compute_class_medians,
                                        impute_ages, fix_invalid_fares)
from modules.feature_engineering import (add_family_size, add_fare_per_person,
                                          add_is_child, add_survival_rate_per_group)
from modules.women_children     import (filter_women_and_children_pandas,
                                        filter_women_and_children_loop,
                                        compare_survival_rates)
from modules.sampling           import sample_groups, compare_sampled_groups
from modules.statistics_calc    import compute_all_statistics, group_statistics
from modules.functional_ops     import run_functional_programming
from modules.report_generator   import generate_report


def print_banner() -> None:
    """Print the project header banner."""
    print("\n" + "=" * 60)
    print("   TITANIC SURVIVAL — COMPLETE STATISTICAL ANALYSIS")
    print("   Python Project  |  All 9 Steps Implemented")
    print("=" * 60)


def main() -> None:
    """
    Master function: executes all 9 analysis steps in order.
    Each step's output is collected and forwarded to the report generator.
    """
    print_banner()

    # ── Display file metadata ─────────────────────────────────────────────────
    file_info = get_file_info(DATA_PATH)
    print(f"\n  File info:")
    print(f"    Path      : {file_info['absolute_path']}")
    print(f"    Exists    : {file_info['exists']}")
    print(f"    Size      : {file_info['size_kb']} KB")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: Load the dataset
    # ─────────────────────────────────────────────────────────────────────────
    df = load_titanic_data(DATA_PATH)

    # If loading failed entirely, abort
    if df.empty:
        print("\n  ✘  Cannot proceed — dataset failed to load. Exiting.")
        sys.exit(1)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: Explore the raw dataset
    # ─────────────────────────────────────────────────────────────────────────
    display_overview(df)
    explore_with_loops(df)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: Handle missing values
    # ─────────────────────────────────────────────────────────────────────────
    missing_summary  = identify_missing_values(df)
    class_medians    = compute_class_medians(df)
    df               = impute_ages(df, class_medians)
    df               = fix_invalid_fares(df)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: Feature engineering — new columns
    # ─────────────────────────────────────────────────────────────────────────
    df = add_family_size(df)
    df = add_fare_per_person(df)
    df = add_is_child(df)
    df = add_survival_rate_per_group(df)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5: Women & Children First analysis
    # ─────────────────────────────────────────────────────────────────────────
    df_wc, df_oth = filter_women_and_children_pandas(df)
    _wc_idx, _oth_idx = filter_women_and_children_loop(df)
    wc_comparison = compare_survival_rates(df, df_wc, df_oth)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6: Random sampling and group comparison
    # ─────────────────────────────────────────────────────────────────────────
    df_surv, df_non, _, _ = sample_groups(df, n_samples=50, seed=42)
    sample_comparison     = compare_sampled_groups(df_surv, df_non)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 7: Descriptive statistics — manual and pandas
    # ─────────────────────────────────────────────────────────────────────────
    all_stats   = compute_all_statistics(df)
    group_stats = group_statistics(df)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 8: Functional programming
    # ─────────────────────────────────────────────────────────────────────────
    functional_results = run_functional_programming(df)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 9: Generate and save the final report
    # ─────────────────────────────────────────────────────────────────────────
    success = generate_report(
        df               = df,
        missing_summary  = missing_summary,
        group_stats      = group_stats,
        wc_comparison    = wc_comparison,
        sample_comparison= sample_comparison,
        all_stats        = all_stats,
        functional_results = functional_results,
        output_path      = REPORT_PATH,
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"  ✔  All 9 steps executed successfully")
    print(f"  ✔  Final DataFrame shape : {df.shape}")
    print(f"  ✔  New columns added     : FamilySize, FarePerPerson, IsChild, "
          f"ClassSurvivalRate")
    if success:
        print(f"  ✔  Report written to     : {REPORT_PATH}")
    else:
        print(f"  ✘  Report write failed   — check permissions on output/")
    print(f"{'='*60}\n")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
