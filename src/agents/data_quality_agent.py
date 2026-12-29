import pandas as pd

def validate_and_heal_dataframe(df: pd.DataFrame, name: str = "Gold 10-Day Data"):
    """
    Detects and auto-heals common backend data issues:
    - Duplicate dates / index
    - Missing (NaN) values
    Returns (healed_df, list_of_fixes_applied)
    """
    fixes = []
    if df is None or df.empty:
        return df, ["No data returned from source."]

    # 1. Fix timezone-mixed duplicate dates
    if df.index.duplicated().any():
        dup_count = int(df.index.duplicated().sum())
        df = df.groupby(df.index).last()
        fixes.append(f"Removed {dup_count} duplicate date row(s) in {name}.")

    # 2. Fix missing values (NaN)
    if df.isna().any().any():
        na_count = int(df.isna().sum().sum())
        df = df.ffill().bfill()
        fixes.append(f"Filled {na_count} missing (NaN) value(s) in {name}.")

    return df, fixes