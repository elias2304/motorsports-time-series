from __future__ import annotations

import numpy as np
import pandas as pd
#from chronos import Chronos2Pipeline
from sktime.forecasting.moirai2 import Moirai2Forecaster
from timesfm3 import ModelConfig, TimesFM3Evaluator

KEYS = ["unique_id", "ds"]

_chronos2_pipe = None
_timesfm_forecaster = None


def predict_chronos2(train_df: pd.DataFrame, h: int, use_log1p: bool = True):
    global _chronos2_pipe

    if _chronos2_pipe is None:
        _chronos2_pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="auto")

    ctx = train_df[KEYS + ["y"]].copy()
    ctx["ds"] = pd.to_datetime(ctx["ds"])
    if use_log1p:
        ctx["y"] = np.log1p(ctx["y"].clip(lower=0))

    fc = _chronos2_pipe.predict_df(
        ctx.rename(columns={"unique_id": "id", "ds": "timestamp", "y": "target"}),
        prediction_length=h,
        quantile_levels=[0.5],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    q_col = "0.5" if "0.5" in fc.columns else fc.columns[-1]
    out = fc.rename(columns={"id": "unique_id", "timestamp": "ds", q_col: "chronos2"})[
        KEYS + ["chronos2"]
    ].copy()
    if use_log1p:
        out["chronos2"] = np.expm1(out["chronos2"])
    out["chronos2"] = out["chronos2"].clip(lower=0)
    return out, _chronos2_pipe


def predict_timesfm(train_df: pd.DataFrame, h: int, use_log1p: bool = True):
    global _timesfm_forecaster

    if _timesfm_forecaster is None:
        cfg = ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch", device="cuda")
        _timesfm_forecaster = TimesFM3Evaluator(cfg)

    df = train_df[KEYS + ["y"]].copy()
    df["ds"] = pd.to_datetime(df["ds"])
    if use_log1p:
        df["y"] = np.log1p(df["y"].clip(lower=0))

    ids, arrays, last_dates = [], [], {}
    for uid, g in df.sort_values("ds").groupby("unique_id", sort=False):
        ids.append(uid)
        arrays.append(g["y"].to_numpy(dtype=np.float32))
        last_dates[uid] = g["ds"].iloc[-1]

    outputs = list(_timesfm_forecaster.predict_batch(arrays, horizon=h, return_quantiles=False))
    rows = []
    for uid, out_obj in zip(ids, outputs):
        fc = np.asarray(out_obj.forecast, dtype=np.float64)[:h]
        if use_log1p:
            fc = np.expm1(fc)
        dates = pd.date_range(last_dates[uid] + pd.Timedelta(days=1), periods=h, freq="D")
        rows.append(pd.DataFrame({"unique_id": uid, "ds": dates, "timesfm": np.clip(fc, 0, None)}))

    return pd.concat(rows, ignore_index=True), _timesfm_forecaster


def predict_moirai2(
    train_df: pd.DataFrame,
    h: int,
    checkpoint_path: str = "Salesforce/moirai-2.0-R-small",
    context_length: int = 200,
    use_log1p: bool = True,
):
    df = train_df[KEYS + ["y"]].copy()
    df["ds"] = pd.to_datetime(df["ds"])
    if use_log1p:
        df["y"] = np.log1p(df["y"].clip(lower=0))

    fh = list(range(1, h + 1))
    rows = []
    forecaster = None

    for uid, g in df.sort_values("ds").groupby("unique_id", sort=False):
        y_series = g.sort_values("ds").tail(context_length).set_index("ds")["y"].asfreq("D")
        forecaster = Moirai2Forecaster(
            checkpoint_path=checkpoint_path,
            context_length=min(context_length, len(y_series)),
            target_dim=1,
        )
        forecaster.fit(y_series)
        fc = forecaster.predict(fh=fh).to_numpy(dtype=np.float64)
        if use_log1p:
            fc = np.expm1(fc)
        dates = pd.date_range(y_series.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
        rows.append(pd.DataFrame({"unique_id": uid, "ds": dates, "moirai2": np.clip(fc, 0, None)}))

    return pd.concat(rows, ignore_index=True), forecaster