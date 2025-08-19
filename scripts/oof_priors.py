# src/features/oof_priors.py
import numpy as np
import pandas as pd

def _detect_cols(df):
    # Try to infer canonical column names
    cand_carrier = [c for c in ["carrier","marketing_carrier","operating_carrier"] if c in df.columns]
    carrier = cand_carrier[0] if cand_carrier else None

    cand_origin  = [c for c in ["origin","Origin","orig","dep_airport"] if c in df.columns]
    cand_dest    = [c for c in ["destination","Destination","dest","arr_airport"] if c in df.columns]
    origin = cand_origin[0] if cand_origin else None
    dest   = cand_dest[0] if cand_dest else None

    cand_hour = [c for c in ["dep_hour_local","dep_hour","departure_hour"] if c in df.columns]
    cand_dow  = [c for c in ["dep_dow","departure_dow","day_of_week"] if c in df.columns]
    hod = cand_hour[0] if cand_hour else None
    dow = cand_dow[0]  if cand_dow  else None

    return origin, dest, carrier, hod, dow

def _smoothed_mean(pos, cnt, prior, m):
    # (pos + m*prior) / (cnt + m)
    return (pos + m * prior) / (cnt + m)

def _build_table(df, keys, y_col, prior_rate, m):
    g = df.groupby(keys, observed=True)[y_col]
    agg = g.agg(pos="sum", cnt="size").reset_index()
    agg["prior"] = _smoothed_mean(agg["pos"].astype(np.float64),
                                  agg["cnt"].astype(np.float64),
                                  float(prior_rate), float(m))
    return agg.drop(columns=["pos","cnt"])

def _apply_with_backoff(val_df, rc_tbl, r_tbl, c_tbl, hod_tbl, dow_tbl,
                        keys, y_col, global_prior):
    out = pd.Series(np.nan, index=val_df.index, dtype=np.float32)

    # route×carrier
    if rc_tbl is not None:
        val_df = val_df.merge(rc_tbl, how="left", on=keys["rc"], suffixes=(None, None))
        out = val_df["prior"].astype(np.float32)
        val_df = val_df.drop(columns=["prior"])

    # route
    if r_tbl is not None:
        val_df = val_df.merge(r_tbl, how="left", on=keys["r"])
        out = out.fillna(val_df["prior"].astype(np.float32))
        val_df = val_df.drop(columns=["prior"])

    # carrier
    if c_tbl is not None:
        val_df = val_df.merge(c_tbl, how="left", on=keys["c"])
        out = out.fillna(val_df["prior"].astype(np.float32))
        val_df = val_df.drop(columns=["prior"])

    # time of day
    if hod_tbl is not None:
        val_df = val_df.merge(hod_tbl, how="left", on=keys["hod"])
        out = out.fillna(val_df["prior"].astype(np.float32))
        val_df = val_df.drop(columns=["prior"])

    # day of week
    if dow_tbl is not None:
        val_df = val_df.merge(dow_tbl, how="left", on=keys["dow"])
        out = out.fillna(val_df["prior"].astype(np.float32))
        val_df = val_df.drop(columns=["prior"])

    # global fallback
    out = out.fillna(np.float32(global_prior))
    return out

def add_oof_priors(
    train_df,
    group_col="ranker_id",
    y_col="selected",
    n_folds=4,
    seed=42,
    m_rc=200, m_r=120, m_c=60, m_hod=40, m_dow=30,
    add_time_priors=True,
    prefix="prior",
    origin_col=None, dest_col=None, carrier_col=None,   # <-- NEW overrides
    dep_hour_col=None, dow_col=None                     # <-- NEW overrides
):
    """
    Returns: train_df with new OOF columns:
      {prefix}_route_carrier, {prefix}_route, {prefix}_carrier,
      optional: {prefix}_hod, {prefix}_dow, and {prefix}_blend (the backoff).
    """

    # --- NEW detection block (place it right here, at the top of the function body) ---
    def _find_col(df, candidates):
        """Return the first matching column name (exact lower match first, then contains)."""
        lower_map = {c.lower(): c for c in df.columns}
        # exact match
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        # contains match
        for c in df.columns:
            cl = c.lower()
            if any(cand in cl for cand in candidates):
                return c
        return None

    origin = origin_col or _find_col(train_df, [
        "origin","origin_iata","origin_code","originairport","origin_airport",
        "dep_airport","departure_airport","departureairport"
    ])
    dest = dest_col or _find_col(train_df, [
        "destination","destination_iata","destination_code","destinationairport","destination_airport",
        "arr_airport","arrival_airport","arrivalairport"
    ])
    carrier = carrier_col or _find_col(train_df, [
        "carrier","carrier_code","marketing_carrier","operating_carrier",
        "marketingcarrier","operatingcarrier","airline","airline_code"
    ])
    hod = dep_hour_col or _find_col(train_df, [
        "dep_hour_local","dep_hour","departure_hour","local_departure_hour","dephourlocal"
    ])
    dow = dow_col or _find_col(train_df, [
        "dep_dow","day_of_week","weekday","departure_dow"
    ])

    # basic sanity checks
    assert y_col in train_df.columns, f"Missing label column: {y_col}"
    assert group_col in train_df.columns, f"Missing group column: {group_col}"
    if carrier is None:
        raise AssertionError(
            "Couldn't find a carrier-like column. Pass carrier_col=... or rename before calling."
        )
    # Route-level priors are optional; if origin/dest are missing, we’ll skip those tables later.
    # --- end detection block ---

    # (optional: cast to category to save memory)
    for c in [origin, dest, carrier]:
        if c and c in train_df.columns and train_df[c].dtype == "object":
            train_df[c] = train_df[c].astype("category")

    # ... continue with your existing fold assignment, table building, backoff application, etc. ...

    df = train_df.copy()

    # Optional time buckets if raw hour present
    if add_time_priors and hod and hod in df.columns:
        # If hour is continuous, bucket to coarse bins to stabilise counts
        if not pd.api.types.is_integer_dtype(df[hod]):
            # try to coerce then bucket
            df[hod] = pd.to_numeric(df[hod], errors="coerce")
        df["__hod_bucket"] = pd.cut(df[hod], bins=[-1,5,9,12,16,20,24],
                                    labels=["late","am_commute","mid_morning","midday","pm_commute","late_evening"]).astype("category")
    else:
        add_time_priors = False

    if add_time_priors and dow and dow in df.columns:
        df["__dow_bucket"] = df[dow].astype("int16") if pd.api.types.is_integer_dtype(df[dow]) else df[dow].astype("category")
    else:
        dow = None  # disable if missing

    # Prepare fold assignment by group (ranker_id)
    rng = np.random.RandomState(seed)
    uniq = df[group_col].drop_duplicates().values
    rng.shuffle(uniq)
    fold_edges = np.array_split(uniq, n_folds)
    group_to_fold = {g: i for i, arr in enumerate(fold_edges) for g in arr}
    df["__fold"] = df[group_col].map(group_to_fold).astype("int8")

    global_rate = float(df[y_col].mean())

    # Prepare output columns
    cols = {
        "rc": f"{prefix}_route_carrier",
        "r":  f"{prefix}_route",
        "c":  f"{prefix}_carrier",
        "hod":f"{prefix}_hod",
        "dow":f"{prefix}_dow",
        "blend": f"{prefix}_blend",
    }
    for c in cols.values():
        if c not in df.columns:
            df[c] = np.nan

    # Fold loop
    for f in range(n_folds):
        val_idx = df.index[df["__fold"] == f]
        trn_idx = df.index[df["__fold"] != f]

        trn = df.loc[trn_idx, [origin,dest,carrier,y_col] + ([ "__hod_bucket"] if add_time_priors else []) + ([ "__dow_bucket"] if add_time_priors and dow else [])]

        # Build tables on TRN folds
        rc_tbl = _build_table(trn, [origin, dest, carrier], y_col, global_rate, m_rc)
        r_tbl  = _build_table(trn, [origin, dest],          y_col, global_rate, m_r)
        c_tbl  = _build_table(trn, [carrier],               y_col, global_rate, m_c)
        hod_tbl = _build_table(trn, ["__hod_bucket"],       y_col, global_rate, m_hod) if add_time_priors else None
        dow_tbl = _build_table(trn, ["__dow_bucket"],       y_col, global_rate, m_dow) if add_time_priors and dow else None

        # Apply to VAL fold with backoff
        keys = {"rc":[origin,dest,carrier], "r":[origin,dest], "c":[carrier],
                "hod":["__hod_bucket"], "dow":["__dow_bucket"]}
        val = df.loc[val_idx, [origin,dest,carrier,y_col] + ([ "__hod_bucket"] if add_time_priors else []) + ([ "__dow_bucket"] if add_time_priors and dow else [])].copy()

        blend = _apply_with_backoff(val, rc_tbl, r_tbl, c_tbl, hod_tbl, dow_tbl, keys, y_col, global_rate)
        df.loc[val_idx, cols["blend"]] = blend.values

        # Also keep the individual OOF priors (optional but handy for analysis)
        # Map via merges to avoid tuple construction overhead
        val = val.merge(rc_tbl, how="left", on=keys["rc"]).rename(columns={"prior": cols["rc"]})
        val = val.merge(r_tbl,  how="left", on=keys["r"]).rename(columns={"prior": cols["r"]})
        val = val.merge(c_tbl,  how="left", on=keys["c"]).rename(columns={"prior": cols["c"]})
        if hod_tbl is not None:
            val = val.merge(hod_tbl, how="left", on=keys["hod"]).rename(columns={"prior": cols["hod"]})
        if dow_tbl is not None:
            val = val.merge(dow_tbl, how="left", on=keys["dow"]).rename(columns={"prior": cols["dow"]})

        for key in [cols["rc"], cols["r"], cols["c"], cols["hod"], cols["dow"]]:
            if key in val:
                df.loc[val_idx, key] = val[key].astype(np.float32).values

    # Final tidy-up
    for key in [cols["rc"], cols["r"], cols["c"], cols["hod"], cols["dow"], cols["blend"]]:
        if key in df.columns:
            df[key] = df[key].astype(np.float32)
    df = df.drop(columns=["__fold"], errors="ignore")
    return df, cols

def fit_full_prior_tables(df, y_col="selected", add_time_priors=True):
    """Fit tables on FULL data for test-time encoding; returns dict of DataFrames + global rate."""
    origin, dest, carrier, hod, dow = _detect_cols(df)
    assert origin and dest and carrier, "Need origin, destination, carrier columns."
    global_rate = float(df[y_col].mean())

    if add_time_priors and "dep_hour" in df.columns and "dep_hour_local" not in df.columns:
        pass  # left for caller to bucket if desired

    tables = {
        "rc": _build_table(df, [origin,dest,carrier], y_col, global_rate, m=200),
        "r":  _build_table(df, [origin,dest],         y_col, global_rate, m=120),
        "c":  _build_table(df, [carrier],             y_col, global_rate, m=60),
    }
    if add_time_priors and "__hod_bucket" in df.columns:
        tables["hod"] = _build_table(df, ["__hod_bucket"], y_col, global_rate, m=40)
    if add_time_priors and "__dow_bucket" in df.columns:
        tables["dow"] = _build_table(df, ["__dow_bucket"], y_col, global_rate, m=30)
    return tables, global_rate
