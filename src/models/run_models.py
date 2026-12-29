import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.target_transforms import GlobalSklearnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBRegressor
from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive, HoltWinters, AutoARIMA
from neuralforecast import NeuralForecast
from neuralforecast.models import MLP, NHITS, KAN

KEYS = ["unique_id", "ds"]

def run_ml(train, calendar, hist_cols, h=31):
    """Fit Ridge and XGBoost on train, forecast the next h days."""

    # hist_exog shifted by h days, so it is known for the whole horizon
    lagged = train[KEYS + hist_cols].copy()
    lagged["ds"] += pd.Timedelta(days=h)
    lagged = lagged.rename(columns={c: f"{c}_lag{h}" for c in hist_cols})

    def merge_features(frame):
        out = (frame.merge(calendar, on=KEYS, how="left")
                    .merge(lagged, on=KEYS, how="left"))
        return out.fillna({c: 0 for c in lagged.columns if c not in KEYS})

    # training rows (the first h days have no lagged values)
    data = merge_features(train[KEYS + ["y"]])
    data = data[data.ds >= data.ds.min() + pd.Timedelta(days=h)]

    # rows to forecast
    cutoff = train.ds.max()
    future = calendar.loc[
        (calendar.ds > cutoff) & (calendar.ds <= cutoff + pd.Timedelta(days=h)), KEYS
    ]
    future = merge_features(future)

    model = MLForecast(
        models={
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "xgb": XGBRegressor(n_estimators=500, learning_rate=0.05,
                                max_depth=6, random_state=42),
        },
        freq="D",
        lags=[1, 7, 14, 28],
        target_transforms=[GlobalSklearnTransformer(
            FunctionTransformer(np.log1p, inverse_func=np.expm1))],
    )
    model.fit(data, static_features=[])

    preds = model.predict(h=h, X_df=future)
    preds[["ridge", "xgb"]] = preds[["ridge", "xgb"]].clip(lower=0)
    return preds, model




def run_stats(train, calendar, hist_cols, h=31, season_length=7):
    """Fit Naive, Seasonal Naive, Holt-Winters, and ARIMA per series."""
    sf = StatsForecast(
        models=[
            Naive(),
            SeasonalNaive(season_length=season_length),
            HoltWinters(season_length=season_length),
            AutoARIMA(season_length=season_length),
        ],
        freq="D",
        n_jobs=-1,
    )
    sf.fit(train[KEYS + ["y"]])
    preds = sf.predict(h=h)
    if "unique_id" not in preds.columns:
        preds = preds.reset_index()

    model_cols = [c for c in preds.columns if c not in KEYS]
    preds = preds.rename(columns={
        "Naive": "naive",
        "SeasonalNaive": "snaive",
        "HoltWinters": "hw",
        "AutoARIMA": "arima",
    })
    renamed_cols = [c for c in preds.columns if c not in KEYS]
    preds[renamed_cols] = preds[renamed_cols].clip(lower=0)
    return preds, sf



def run_neural(train, calendar, hist_cols, h=31, futr_cols=(), max_steps=300, input_size=84):
    """Fit MLP, NHITS, and KAN on log1p pageviews, return expm1 forecasts."""
    futr_cols = list(futr_cols)

    train_df = train.copy()
    train_df["ds"] = pd.to_datetime(train_df["ds"])

    cal_df = calendar.copy()
    cal_df["ds"] = pd.to_datetime(cal_df["ds"])

    cutoff = train_df["ds"].max()
    horizon_end = cutoff + pd.Timedelta(days=h)

    y_df = train_df[KEYS + ["y"]].copy()
    y_df["y"] = np.log1p(y_df["y"].clip(lower=0))

    if futr_cols:
        cal_features = cal_df[KEYS + futr_cols].drop_duplicates(subset=KEYS)
        y_df = y_df.merge(cal_features, on=KEYS, how="left", validate="one_to_one")
        y_df[futr_cols] = y_df[futr_cols].fillna(0)

    futr_df = cal_df.loc[
        (cal_df["ds"] > cutoff) & (cal_df["ds"] <= horizon_end),
        KEYS + futr_cols,
    ].copy()
    if futr_cols:
        futr_df[futr_cols] = futr_df[futr_cols].fillna(0)

    decay_steps = max(1, int(max_steps) // 3)

    nf = NeuralForecast(
        models=[
            MLP(h=h, input_size=input_size, futr_exog_list=futr_cols, max_steps=max_steps),
            NHITS(h=h, input_size=input_size, futr_exog_list=futr_cols, max_steps=max_steps),
            KAN(h=h, input_size=input_size, futr_exog_list=futr_cols, max_steps=max_steps),
        ],
        freq="D",
    )

    for m in nf.models:
        if getattr(m, "lr_decay_steps", None) is not None and not isinstance(m.lr_decay_steps, int):
            m.lr_decay_steps = decay_steps

    nf.fit(df=y_df)
    
    preds = nf.predict(futr_df=futr_df).reset_index()

    for col in ["MLP", "NHITS", "KAN"]:
        if col in preds.columns:
            preds[col] = np.expm1(preds[col]).clip(lower=0)

    preds = preds.rename(columns={"MLP": "mlp", "NHITS": "nhits", "KAN": "kan"})
    return preds[KEYS + ["mlp", "nhits", "kan"]], nf



def run_foundation(train,calendar,hist_cols,h=31,predictors=None):
    """
    Run zero-shot/fine-tuned foundation forecasters (Chronos-2, TimesFM, Moirai 2.0).

    `predictors` is a dict mapping output column name -> callable(train_df, h) -> DataFrame[KEYS + [col]].
    """
    if not predictors:
        raise ValueError("Pass `predictors` dict for chronos2, timesfm, and moirai2.")

    cutoff = train["ds"].max()
    future_keys = calendar.loc[
        (calendar["ds"] > cutoff) & (calendar["ds"] <= cutoff + pd.Timedelta(days=h)),
        KEYS,
    ].drop_duplicates()

    merged = future_keys.copy()
    loaded = {}

    for name, predict_fn in predictors.items():
        part, handle = predict_fn(train[KEYS + ["y"]], h)
        part = part[KEYS + [name]].copy()
        part[name] = part[name].clip(lower=0)
        merged = merged.merge(part, on=KEYS, how="left", validate="one_to_one")
        loaded[name] = handle

    return merged, loaded