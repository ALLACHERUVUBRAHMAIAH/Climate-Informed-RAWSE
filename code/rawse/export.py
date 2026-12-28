"""STEP 10 - one Excel workbook (one sheet per table) + manifest in Markdown."""
import glob
import os

import pandas as pd

import config
from rawse.utils import MANIFEST, get_logger

log = get_logger()


def run():
    files = sorted(glob.glob(os.path.join(config.TAB_DIR, "T*.csv")))
    with pd.ExcelWriter(os.path.join(config.OUT_DIR, "ALL_TABLES.xlsx")) as xw:
        idx = pd.read_csv(MANIFEST)
        idx.to_excel(xw, sheet_name="INDEX", index=False)
        for f in files:
            name = os.path.basename(f)[:-4]
            pd.read_csv(f).to_excel(xw, sheet_name=name[:31], index=False)
    m = pd.read_csv(MANIFEST)
    with open(os.path.join(config.OUT_DIR, "MANIFEST.md"), "w") as fh:
        fh.write("# Output index\n\nEvery table and figure is a separate file. "
                 "Reviewer codes: R1 = 'General Remarks' report (Reviewer 1.pdf), R2 = Reviewer 2.docx, "
                 "R3 = Reviewer 3.docx, R4 = Reviewer 4.docx; 'm' = minor comment.\n\n")
        for kind in ["table", "figure"]:
            fh.write(f"## {kind.title()}s\n\n| ID | File | Caption | Answers |\n|---|---|---|---|\n")
            for _, r in m[m.kind == kind].sort_values("id").iterrows():
                cap = str(r.caption).replace("|", "/")
                fh.write(f"| {r.id} | `{r.file}` | {cap} | {r.answers_reviewer_comments} |\n")
            fh.write("\n")
    log.info(f"[export] {len(files)} tables -> ALL_TABLES.xlsx; manifest written")
    key_results()


def _t(fid):
    f = glob.glob(os.path.join(config.TAB_DIR, f"{fid}_*.csv"))
    return pd.read_csv(f[0]) if f else None


def key_results():
    """Plain-language numbers for the response letter, read from the output tables."""
    L = ["# Key results (auto-generated from outputs/tables)\n",
         "Copy numbers from here into the response letter and manuscript; every number below "
         "comes from the table named in brackets.\n"]
    T14, T16, T17, T18, T22 = _t("T14"), _t("T16"), _t("T17"), _t("T18"), _t("T22")
    if T14 is not None:
        L.append("## Accuracy by horizon, district-mean test RMSE [T14]\n")
        piv = T14.pivot(index="model", columns="H", values="districtMean_RMSE")
        L.append(piv.round(5).to_markdown() + "\n")
    if T17 is not None:
        L.append("## Skill vs persistence and AR (MSE skill score, district mean) [T17]\n")
        sel = T17[T17.model.isin(["AR", "ARX", "XGBoost", "GRU_SMonly", "GRU", "Ens_Mean", "RAWSE", "RAWSE_Rolling"])]
        L.append(sel.pivot(index="model", columns="H", values="SS_vs_persistence").round(3).to_markdown() + "\n")
        L.append("Skill vs AR(p):\n")
        L.append(sel.pivot(index="model", columns="H", values="SS_vs_AR").round(3).to_markdown() + "\n")
    if T18 is not None:
        L.append("## Ensemble ablation: % RMSE reduction vs equal-weight mean, 95% block-bootstrap CI [T18]\n")
        T18["cell"] = T18.apply(lambda r: f"{r.pct_RMSE_reduction_vs_Ens_Mean:.2f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}]", axis=1)
        L.append(T18.pivot(index="variant", columns="H", values="cell").to_markdown() + "\n")
    if T22 is not None:
        L.append("## Base-learner error correlation and lambda* by horizon [T22]\n")
        L.append(T22.round(3).to_markdown(index=False) + "\n")
    if T16 is not None:
        L.append("## Win counts (use these everywhere) [T16]\n")
        L.append(T16.to_markdown(index=False) + "\n")
    T55 = _t("T55")
    if T55 is not None:
        L.append("## Every model ranked (district-mean test metrics, overall rank over 8 metrics) [T55]\n")
        for H in sorted(T55.H.unique()):
            g = T55[T55.H == H].sort_values("overall_rank")[["overall_rank", "model", "family", "RMSE", "MAE", "R2", "KGE", "Willmott_d"]]
            L.append(f"### H{H}\n"); L.append(g.round(5).to_markdown(index=False) + "\n")
    for fid, title in [("T30", "Prediction intervals (nominal 95%) [T30]"),
                       ("T40", "Daily warning classes vs persistence [T40]"),
                       ("T41", "Drought onset events [T41]"),
                       ("T43", "Diebold-Mariano summary [T43]"),
                       ("T44", "Effect sizes with block-bootstrap CI [T44]"),
                       ("T27", "Land-model ET sensitivity at H1 [T27]"),
                       ("T26", "Permutation importance by predictor group [T26]"),
                       ("T51", "Rolling-origin skill by year class [T51]"),
                       ("T52", "Ensemble variants vs equal mean by season, 95% CI [T52]"),
                       ("T53", "Drought / normal / wet years [T53]"),
                       ("T62b", "RAWSE vs every model, Diebold-Mariano summary [T62b]"),
                       ("T63", "Friedman / Iman-Davenport test, all models [T63]")]:
        t = _t(fid)
        if t is not None:
            L.append(f"## {title}\n"); L.append(t.round(4).to_markdown(index=False) + "\n")
    with open(os.path.join(config.OUT_DIR, "KEY_RESULTS.md"), "w") as fh:
        fh.write("\n".join(L))
    log.info("[export] KEY_RESULTS.md written")
