import pandas as pd
from data_prep import folds

KEYS = ["unique_id", "ds"]


def evaluate(end, runner, df, hist_cols, cal_enc, runner_kwargs, n_folds=12):
    """
    walk-forward validation with expanding window across monthly folds.
    """
    results, models = [], {}
    for cutoff, train, valid in folds(df, end, hist_cols, n=n_folds):
        h = valid["ds"].nunique()  # exact days in this validation month
        preds, model = runner(train, cal_enc, hist_cols, h=h, **runner_kwargs)
        res = valid[KEYS + ["y"]].merge(preds, on=KEYS, validate="one_to_one")
        results.append(res.assign(cutoff=cutoff))
        models[cutoff] = model
    return pd.concat(results, ignore_index=True), models