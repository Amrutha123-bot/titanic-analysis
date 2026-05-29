# =============================================================================
# MODULE: data_loader.py
# PURPOSE: Handles all CSV file loading with robust error handling.
#          Implements Step 1 of the project specification.
# CONCEPTS: try-except, FileNotFoundError, PermissionError, pandas read_csv
# =============================================================================

import pandas as pd
import os


def load_titanic_data(filepath: str) -> pd.DataFrame:
    """
    Load the Titanic CSV dataset into a pandas DataFrame.

    Uses try-except to gracefully handle:
        - FileNotFoundError : file does not exist at the given path
        - PermissionError   : insufficient OS permissions to read the file
        - pd.errors.EmptyDataError : CSV exists but contains no data
        - Exception         : any other unexpected I/O or parse error

    Parameters
    ----------
    filepath : str
        Absolute or relative path to the titanic.csv file.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame, or empty DataFrame on failure.
    """
    print(f"\n{'='*60}")
    print("  STEP 1 — LOADING DATASET")
    print(f"{'='*60}")
    print(f"  Attempting to read: {filepath}")

    df = pd.DataFrame()   # safe default — returned on any failure

    try:
        # ── Primary read ──────────────────────────────────────────────────
        df = pd.read_csv(filepath)

        # Basic sanity check: ensure the expected columns are present
        required_cols = {'PassengerId', 'Survived', 'Pclass', 'Sex', 'Age', 'Fare'}
        missing_cols  = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"CSV is missing expected columns: {missing_cols}")

        print(f"  ✔  Successfully loaded {len(df):,} rows × {len(df.columns)} columns.")

    except FileNotFoundError:
        # The file path simply does not exist on disk
        print(f"\n  ✘  ERROR — FileNotFoundError")
        print(f"     The file '{filepath}' was NOT found.")
        print(f"     → Please place 'titanic.csv' in the 'data/' folder and retry.\n")

    except PermissionError:
        # OS-level access denied (read-only filesystem, locked file, etc.)
        print(f"\n  ✘  ERROR — PermissionError")
        print(f"     You do not have permission to read '{filepath}'.")
        print(f"     → Check file permissions with: ls -l {filepath}\n")

    except pd.errors.EmptyDataError:
        # File exists but contains zero bytes or only a header row
        print(f"\n  ✘  ERROR — EmptyDataError")
        print(f"     '{filepath}' is empty or contains no parsable data.")
        print(f"     → Ensure you downloaded the complete Titanic CSV.\n")

    except ValueError as ve:
        # Custom validation error raised above
        print(f"\n  ✘  ERROR — ValueError: {ve}")
        print(f"     → Verify the CSV matches the expected Titanic schema.\n")

    except Exception as ex:
        # Catch-all for any other unexpected error (encoding, disk fault, …)
        print(f"\n  ✘  ERROR — Unexpected Exception: {type(ex).__name__}: {ex}")
        print(f"     → Check the file integrity and try again.\n")

    return df


def get_file_info(filepath: str) -> dict:
    """
    Return basic OS-level metadata about the CSV file.

    Parameters
    ----------
    filepath : str

    Returns
    -------
    dict with keys: exists, size_kb, absolute_path
    """
    info = {"exists": False, "size_kb": 0, "absolute_path": "N/A"}
    try:
        if os.path.exists(filepath):
            info["exists"]        = True
            info["size_kb"]       = round(os.path.getsize(filepath) / 1024, 2)
            info["absolute_path"] = os.path.abspath(filepath)
    except Exception as ex:
        print(f"  Warning — could not retrieve file info: {ex}")
    return info
