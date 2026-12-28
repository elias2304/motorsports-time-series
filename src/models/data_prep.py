import pandas as pd


def folds(df, end, hist_cols, n=12):
    """
    df        : merged DataFrame with a datetime column ds
    end       : last day of the split, must be a month end
    hist_cols : hist_exog columns, removed from valid to avoid leakage
    n         : number of monthly folds
    """
    end = pd.Timestamp(end)
    if not end.is_month_end:
        raise ValueError(f"end must be a month end, got {end.date()}")

    for i in range(n, 0, -1):
        cutoff = end - pd.offsets.MonthEnd(i)
        month_end = cutoff + pd.offsets.MonthEnd(1)
        train = df[df.ds <= cutoff]
        valid = df[(df.ds > cutoff) & (df.ds <= month_end)]
        yield cutoff, train, valid.drop(columns=hist_cols)
        

def encode(table, keys):
    """One-hot encode text columns, fill missing values with 0."""
    x = table.drop(columns=keys)
    text = x.select_dtypes(exclude=["number", "bool"]).columns
    x = pd.get_dummies(x, columns=list(text), dtype=int).fillna(0).astype(float)
    return pd.concat([table[keys], x], axis=1)