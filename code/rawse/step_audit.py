"""
STEP 1 - Data provenance, quality and design audit.
Answers R1-2, R1 minor 7, R2-1, R3-1, R3-2, R3-8, R3 minor 2-3, R4-3, R4 minor 1.
"""
import numpy as np
import pandas as pd
import pymannkendall as mk

import config
from rawse import data as D
from rawse.drought import annual_classes
from rawse.plotstyle import plt
from rawse.utils import get_logger, save_fig, save_table

log = get_logger()

PROVENANCE = [
    # column, POWER code, long name, units, product, native grid, level/depth, role
    ("SoilMoisture_RootZone_frac", "GWETROOT", "Root Zone Soil Wetness", "0-1 (dimensionless)",
     "MERRA-2 land surface model (catchment LSM)", "0.5 deg x 0.625 deg", "0-100 cm", "TARGET"),
    ("Rainfall_mm", "PRECTOTCORR", "Precipitation Corrected", "mm/day", "MERRA-2", "0.5 x 0.625",
     "surface", "predictor"),
    ("Temp_Mean_C", "T2M", "Temperature at 2 Meters", "degC", "MERRA-2", "0.5 x 0.625", "2 m",
     "predictor"),
    ("RelativeHumidity_pct", "RH2M", "Relative Humidity at 2 Meters", "%", "MERRA-2",
     "0.5 x 0.625", "2 m", "predictor"),
    ("surface_pressure_kPa", "PS", "Surface Pressure", "kPa", "MERRA-2", "0.5 x 0.625",
     "surface", "predictor"),
    ("SolarRad_MJm2", "ALLSKY_SFC_SW_DWN", "All Sky Surface Shortwave Downward Irradiance",
     "MJ/m2/day", "GEWEX SRB (1983-2000) / CERES SYN1deg (2001-)", "1 deg x 1 deg", "surface",
     "predictor (1981-1983 = day-of-year climatology, imputed)"),
    ("WindSpeed_ms", "WS2M", "Wind Speed at 2 Meters", "m/s", "MERRA-2", "0.5 x 0.625", "2 m",
     "predictor"),
    ("ET0 (computed)", "derived", "FAO-56 Penman-Monteith reference ET", "mm/day",
     "computed from T2M, RH2M, WS2M, ALLSKY_SFC_SW_DWN, PS", "-", "-",
     "predictor (replaces land-model ET)"),
    ("Evapotranspiration_mm", "EVPTRNS (verify in POWER CSV header)",
     "Evapotranspiration (land-model ACTUAL ET)", "mm/day", "MERRA-2 land surface model",
     "0.5 x 0.625", "surface", "EXCLUDED (same land model as target; sensitivity run only)"),
    ("SoilMoisture_Surface_frac", "GWETTOP", "Surface Soil Wetness", "0-1", "MERRA-2 LSM",
     "0.5 x 0.625", "0-5 cm", "EXCLUDED (proxy of target)"),
    ("SoilMoisture_Profile_frac", "GWETPROF", "Profile Soil Moisture", "0-1", "MERRA-2 LSM",
     "0.5 x 0.625", "surface to bedrock", "EXCLUDED (proxy of target)"),
    ("SoilTemp_Surface_C", "TS", "Earth Skin Temperature", "degC", "MERRA-2", "0.5 x 0.625",
     "skin", "EXCLUDED (VIF > 100 with T2M)"),
]


def _vif(X):
    from numpy.linalg import lstsq
    out = {}
    Z = (X - X.mean()) / X.std()
    for c in Z.columns:
        others = Z.drop(columns=c).to_numpy(); y = Z[c].to_numpy()
        A = np.c_[np.ones(len(y)), others]
        beta = lstsq(A, y, rcond=None)[0]
        r2 = 1 - np.sum((y - A @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        out[c] = 1 / max(1 - r2, 1e-9)
    return pd.Series(out)


def run():
    raw = D.load_raw(); dists = D.districts(raw)
    b = D.split_boundaries(raw[config.DATE_COL])

    # ---------------- provenance
    prov = pd.DataFrame(PROVENANCE, columns=["dataset_column", "POWER_code", "long_name", "units",
                                             "source_product", "native_grid", "depth_or_height",
                                             "role_in_study"])
    save_table(prov, "T01", "data_provenance_POWER_variables",
               "NASA POWER variables, codes, source products, grids, depths and role",
               "R1-2, R1m7, R3-1, R4-3")

    # ---------------- grid cells (single point = single MERRA-2 cell)
    rows = []
    for d in dists:
        s = raw[raw[config.DIST_COL] == d].iloc[0]
        lat, lon = s["Latitude"], s["Longitude"]
        clat = np.round(lat / config.MERRA2_DLAT) * config.MERRA2_DLAT
        clon = np.round(lon / config.MERRA2_DLON) * config.MERRA2_DLON
        rows.append(dict(district=d, query_lat=lat, query_lon=lon, merra2_cell_lat=clat,
                         merra2_cell_lon=clon, cell_id=f"{clat:.2f}N_{clon:.3f}E"))
    cells = pd.DataFrame(rows)
    cells["districts_sharing_cell"] = cells.groupby("cell_id")["district"].transform(
        lambda s: ", ".join(s) if len(s) > 1 else "-")
    # are any target series identical between districts?
    piv = raw.pivot(index=config.DATE_COL, columns=config.DIST_COL, values=config.TARGET)[dists]
    cells["max_target_corr_with_other_district"] = [
        round(float(piv.corr()[d].drop(d).max()), 4) for d in dists]
    save_table(cells, "T02", "district_point_and_MERRA2_cell",
               "Each district = the single MERRA-2 grid cell containing its coordinate (POWER point "
               "query, no areal averaging)", "R3-1, R4-3, R1m7")

    # ---------------- gaps / missing / imputation
    rows = []
    for d in dists:
        s = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)
        full = pd.date_range(s.index.min(), s.index.max())
        rs = s["SolarRad_MJm2"]
        imputed = (rs * 100 - np.round(rs * 100)).abs() > 1e-6
        rows.append(dict(district=d, first_date=s.index.min().date(), last_date=s.index.max().date(),
                         n_days=len(s), missing_calendar_days=len(full) - len(s),
                         missing_values=int(s.isna().sum().sum()),
                         duplicated_dates=int(s.index.duplicated().sum()),
                         solar_rad_imputed_days=int(imputed.sum()),
                         solar_rad_imputed_years=",".join(map(str, sorted(set(s.index[imputed].year)))),
                         imputation_method="POWER has no ALLSKY_SFC_SW_DWN before mid-1983: "
                                           "day-of-year climatology was used"))
    save_table(pd.DataFrame(rows), "T03", "missing_values_gaps_imputation_audit",
               "Missing values, calendar gaps and the solar-radiation imputation actually applied",
               "R3m2, R1m7")

    # ---------------- quantization of the target
    rows = []
    for d in dists:
        y = raw.loc[raw[config.DIST_COL] == d, config.TARGET]
        u = np.sort(y.unique())
        rows.append(dict(district=d, n_unique_values=len(u), min_value_floor=u[0],
                         share_at_floor_pct=100 * float((y == u[0]).mean()),
                         median_grid_step=float(np.median(np.diff(u))), max_value=u[-1],
                         lag1_autocorrelation=float(y.autocorr(1))))
    save_table(pd.DataFrame(rows), "T04", "target_quantization_floor_autocorrelation",
               "GWETROOT is reported with 2 decimals: unique values, dry-season floor and "
               "lag-1 autocorrelation", "R1 general, R1m8, R3-3")

    # ---------------- split dates
    lab = ["train", "validation", "calibration", "test"]
    use = ["model fitting; scaler, winsor limits, SSMI climatology, AR order (BIC)",
           "early stopping; ensemble weights; lambda/tau (blocked OOF)",
           "conformal quantile ONLY (never used for model or weight selection)",
           "final evaluation only"]
    sp = pd.DataFrame({"split": lab, "first_target_date": [b[0], b[1], b[2], b[3]],
                       "last_target_date": [b[1] - pd.Timedelta(days=1), b[2] - pd.Timedelta(days=1),
                                            b[3] - pd.Timedelta(days=1), b[4]],
                       "fraction": config.SPLIT_FRACTIONS, "used_for": use})
    sp["n_days"] = (pd.to_datetime(sp["last_target_date"]) - pd.to_datetime(sp["first_target_date"])).dt.days + 1
    sp["note"] = ("Samples are assigned by TARGET date. Input windows (t-29..t) may start in the "
                  "previous block: those are past observations available at issue time, not leakage.")
    save_table(sp, "T05", "split_calendar_dates",
               "Exact calendar dates of train / validation / calibration / test (all districts, all horizons)",
               "R4m1, R3-5, R4-4, R3m4, R4m5")

    # ---------------- forecast timing + leakage unit test
    rows = []
    for d in dists:
        sub = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)
        for t0 in [b[1], b[3]]:
            rows.append(dict(district=d, t0=t0.date(), max_feature_change_when_future_corrupted=
                             D.leakage_test(sub, d, t0)))
    lt = pd.DataFrame(rows); lt["passed"] = lt.iloc[:, 2] < 1e-12
    save_table(lt, "T06", "lookahead_leakage_unit_test",
               "Corrupting all rows after t0 leaves every feature at t0 unchanged (0 = no look-ahead)",
               "R3-2, R1-4, R4-3")
    timing = pd.DataFrame([
        ("issue date t", "last day of observed data used"),
        ("input window", f"days t-{config.WINDOW - 1} .. t (all predictors, incl. same-day t met data)"),
        ("target", "root-zone wetness on day t + H, H in " + str(config.HORIZONS)),
        ("future meteorology", "never used (no weather forecasts); longer horizons are true forecasts"),
        ("engineered features", "trailing windows only (rain_7d, rain_30d, API, 7-day water balance)"),
        ("scaling / winsorising", f"mean, SD and {config.WINSOR_PCT} percentiles of TRAIN rows only"),
        ("target transform", f"{config.TARGET_MODE}: deep nets learn y(t+H) - y(t); metrics on y"),
        ("operational latency", "POWER/MERRA-2 meteorology is released with a delay (MERRA-2 ~ weeks; "
                                "POWER near-real-time ~ days), so this is a retrospective forecast "
                                "experiment (hindcast with forecast-time information)."),
    ], columns=["item", "definition"])
    save_table(timing, "T07", "forecast_timing_definition",
               "Exact definition of issue date, input window, target and information set",
               "R1-4, R3-2, R4-3, R4-6")

    # ---------------- features, ET0, collinearity
    feats = []
    for d in dists:
        sub = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)
        f = D.build_features(sub, d); f["district"] = d
        f["SoilTemp_Surface_C"] = sub["SoilTemp_Surface_C"].values; feats.append(f)
    F = pd.concat(feats)
    cand = ["rain", "tmean", "rh", "ps", "rs", "wind", "et0", "et_landmodel", "SoilTemp_Surface_C"]
    trF = F[F.index < b[1]].dropna(subset=cand)
    vif_all = _vif(trF[cand]); vif_used = _vif(trF[[c for c in D.EXOG] + ["ps"]])
    corr_sm = trF[cand + ["sm"]].corr()["sm"].drop("sm")
    vt = pd.DataFrame({"VIF_all_candidates": vif_all, "VIF_final_predictor_set": vif_used,
                       "pearson_r_with_target": corr_sm}).reset_index().rename(columns={"index": "variable"})
    vt["decision"] = vt["variable"].map({
        "et_landmodel": "excluded: land-model actual ET (circular with target)",
        "SoilTemp_Surface_C": "excluded: collinear with air temperature",
        "et0": "kept: FAO-56 ET0 (atmospheric demand). VIF>10 because ET0 is a function of T, RH, Rs, wind; importance is therefore reported by predictor GROUP"}).fillna("kept")
    save_table(vt, "T08", "collinearity_VIF_and_correlation_with_target",
               "VIF (training rows, pooled districts) incl. reference ET0 and land-model ET",
               "R2-1, R1-2, R4-3")
    cm = trF[[c for c in cand if c != "SoilTemp_Surface_C"] + ["sm"]].corr()
    save_table(cm, "T09", "predictor_correlation_matrix", "Pearson correlations (training rows)",
               "R2-1", index=True)
    et = F.groupby("district").apply(lambda g: pd.Series({
        "r(ET0, SM)": g["et0"].corr(g["sm"]), "r(landmodelET, SM)": g["et_landmodel"].corr(g["sm"]),
        "r(ET0, landmodelET)": g["et0"].corr(g["et_landmodel"]),
        "mean_ET0_mm_day": g["et0"].mean(), "mean_landmodelET_mm_day": g["et_landmodel"].mean()}))
    save_table(et, "T10", "ET0_vs_landmodel_ET_by_district",
               "FAO-56 ET0 behaves as atmospheric demand; the dataset's ET column tracks soil wetness",
               "R1-2, R2-1, R4-3", index=True)

    # ---------------- trends (modified Mann-Kendall) and annual classes
    rows, ann_tabs = [], []
    for d in dists:
        s = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)[config.TARGET]
        ann = s.groupby(s.index.year).mean()
        r = mk.hamed_rao_modification_test(ann.values)
        rows.append(dict(district=d, trend=r.trend, z=r.z, p_value=r.p,
                         sen_slope_per_decade=10 * r.slope, n_years=len(ann)))
        a = annual_classes(s, b[1]); a.insert(0, "district", d); ann_tabs.append(a)
    save_table(pd.DataFrame(rows), "T11", "annual_trend_HamedRao_modified_MK",
               "Trend in annual mean root-zone wetness (autocorrelation-corrected MK, Sen slope). "
               "Describes the reanalysis product, not observed climate change.", "R3-8")
    A = pd.concat(ann_tabs)

    # ---------------- homogeneity of the 1981-2025 inputs (source-product changes, R3-8)
    rows = []
    for d in dists:
        s = raw[raw[config.DIST_COL] == d].set_index(config.DATE_COL)
        for col in ["Rainfall_mm", "Temp_Mean_C", "RelativeHumidity_pct", "SolarRad_MJm2",
                    "WindSpeed_ms", config.TARGET]:
            ann = s[col].groupby(s.index.year).mean().values; n = len(ann)
            U = np.array([np.sign(ann[:k + 1, None] - ann[None, k + 1:]).sum() for k in range(n - 1)])
            K = np.abs(U).max(); kk = int(np.abs(U).argmax())
            p = min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))
            rows.append(dict(district=d, variable=col, change_point_year=int(s.index.year.min()) + kk + 1,
                             pettitt_K=K, p_value=p, significant_5pct=p < 0.05,
                             mean_before=ann[:kk + 1].mean(), mean_after=ann[kk + 1:].mean()))
    save_table(pd.DataFrame(rows), "T11b", "homogeneity_Pettitt_change_points",
               "Pettitt change-point test on annual means: flags possible discontinuities from "
               "source-product changes (e.g. solar radiation GEWEX->CERES in 2001, imputed 1981-83)",
               "R3-8")
    save_table(A, "T12", "annual_drought_normal_wet_years",
               "Annual classes: < P20 / > P80 of TRAINING-year annual means (distinct from daily SSMI classes)",
               "R2m4, R4m4")

    # ================= figures
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for _, r in cells.iterrows():
        ax.add_patch(plt.Rectangle((r.merra2_cell_lon - config.MERRA2_DLON / 2,
                                    r.merra2_cell_lat - config.MERRA2_DLAT / 2),
                                   config.MERRA2_DLON, config.MERRA2_DLAT, fill=False, lw=1.2, ec="grey"))
        ax.plot(r.query_lon, r.query_lat, "o", ms=9, color="#D55E00")
        ax.annotate(r.district, (r.query_lon, r.query_lat), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg N)")
    ax.set_title("District query points and their MERRA-2 grid cells (0.5 x 0.625 deg)")
    ax.set_aspect("equal"); ax.autoscale()
    save_fig(fig, "F01", "district_points_MERRA2_cells", "Each district is one MERRA-2 cell", "R3-1, R4-3")

    fig, ax = plt.subplots(figsize=(14, 5))
    for d in dists:
        s = piv[d].resample("MS").mean()
        ax.plot(s.index, s.values, label=d, lw=1.2)
    for x in b[1:4]:
        ax.axvline(x, color="k", ls="--", lw=1)
    ax.set_ylabel("Root-zone soil wetness (GWETROOT, -)"); ax.legend(ncol=4)
    ax.set_title("Monthly mean target series 1981-2025; dashed lines = train | val | cal | test")
    save_fig(fig, "F02", "target_series_full_record", "Full record with split boundaries", "R4m1, R3-8")

    fig, ax = plt.subplots(figsize=(9, 5))
    y = piv[dists[0]]
    vc = y.value_counts().sort_index()
    ax.bar(vc.index, vc.values, width=0.008, color="#0072B2")
    ax.set_xlabel("GWETROOT value"); ax.set_ylabel("Days")
    ax.set_title(f"Quantized target with dry-season floor ({dists[0]})")
    save_fig(fig, "F03", "target_quantization_histogram", "Target values are discrete (2 decimals)",
             "R1m8, R3-3")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    sm = F.sample(min(20000, len(F)), random_state=0)
    axs[0].scatter(sm["et_landmodel"], sm["sm"], s=3, alpha=0.3, color="#D55E00")
    axs[0].set_title(f"Land-model ET vs target (r = {F['et_landmodel'].corr(F['sm']):.2f})")
    axs[0].set_xlabel("Dataset 'Evapotranspiration' (mm/day)"); axs[0].set_ylabel("GWETROOT (-)")
    axs[1].scatter(sm["et0"], sm["sm"], s=3, alpha=0.3, color="#0072B2")
    axs[1].set_title(f"FAO-56 ET0 vs target (r = {F['et0'].corr(F['sm']):.2f})")
    axs[1].set_xlabel("Reference ET0 (mm/day)"); axs[1].set_ylabel("GWETROOT (-)")
    save_fig(fig, "F04", "ET0_vs_landmodel_ET_scatter",
             "Why land-model ET was replaced by FAO-56 ET0", "R1-2, R2-1, R4-3")

    import seaborn as sns
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 11})
    ax.set_title("Predictor correlations (training rows)")
    save_fig(fig, "F05", "predictor_correlation_heatmap", "Collinearity incl. ET0", "R2-1")

    fig, ax = plt.subplots(figsize=(13, 3.6))
    W = config.WINDOW
    ax.barh(1, W, left=-W + 1 - 0.5, height=0.5, color="#56B4E9")
    ax.text(-W / 2, 1, f"input window: days t-{W - 1} .. t\n(soil wetness + meteorology + ET0)",
            ha="center", va="center")
    for h in config.HORIZONS:
        ax.plot(h, 0.3, "v", ms=12, color="#D55E00"); ax.text(h, 0.05, f"t+{h}", ha="center")
    ax.axvline(0, color="k", lw=2); ax.text(0.3, 1.45, "issue date t", fontsize=config.FONT_SIZE)
    ax.set_ylim(-0.2, 1.7); ax.set_yticks([]); ax.set_xlabel("day relative to issue date")
    ax.set_title("Forecast set-up: no information after day t is used")
    save_fig(fig, "F06", "forecast_timing_schematic", "Input window and targets", "R1-4, R3-2, R4-3")

    fig, ax = plt.subplots(figsize=(13, 2.8))
    cols = ["#56B4E9", "#E69F00", "#CC79A7", "#009E73"]
    for i, l in enumerate(lab):
        ax.barh(0, (b[i + 1] - b[i]).days, left=b[i], color=cols[i], edgecolor="k")
        ax.text(b[i] + (b[i + 1] - b[i]) / 2, 0, f"{l}\n{b[i].date()}", ha="center", va="center",
                fontsize=config.FONT_SIZE - 2)
    ax.set_yticks([]); ax.set_title("Chronological split by target date (70 / 10 / 5 / 15 %)")
    save_fig(fig, "F07", "split_timeline", "Split calendar", "R4m1, R3-5")

    fig, ax = plt.subplots(figsize=(12, 5))
    for d in dists:
        a = A[A.district == d]; ax.plot(a.year, a.annual_mean_sm, marker="o", ms=3, label=d)
    ax.set_xlabel("Year"); ax.set_ylabel("Annual mean GWETROOT (-)"); ax.legend(ncol=4)
    ax.set_title("Annual mean root-zone wetness (reanalysis product)")
    save_fig(fig, "F08", "annual_mean_series_trend", "Annual series used for MK test", "R3-8")
    log.info("[audit] done")
