"""
Download independent root-zone soil moisture for the seven district points and write
data/external/<source>.csv  (columns: Date, District, value, source)  for STEP 8.

Products (Google Earth Engine catalogue - check the latest collection versions):
  * ERA5-Land daily aggregates, 0-100 cm = depth-weighted layers 1-3
        ECMWF/ERA5_LAND/DAILY_AGGR  volumetric_soil_water_layer_1/2/3  (m3/m3, ~9 km)
  * SMAP L4 Global 3-hourly 9 km root zone (0-100 cm), 2015-03 onward
        NASA/SMAP/SPL4SMGP/008  sm_rootzone  (m3/m3)  - use /007 if /008 is unavailable

Usage:
    pip install earthengine-api
    earthengine authenticate
    python tools/gee_export_independent.py --project <your-gcp-project> --start 2015-04-01 --end 2025-12-31

Optional: --boundaries <ee asset path of official Karnataka district polygons with a
'District' property> to ALSO export district-area means (Vijayanagara was created in 2021
and is missing from GAUL 2015 - use the official state boundaries).
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402


def main():
    import ee
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--start", default="2015-04-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--boundaries", default=None)
    a = ap.parse_args()
    ee.Initialize(project=a.project)

    raw = pd.read_csv(config.DATA_PATH)
    pts = raw.groupby("District")[["Latitude", "Longitude"]].first()
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.Longitude, r.Latitude]), {"District": d})
                               for d, r in pts.iterrows()])
    regions = {"point": fc}
    if a.boundaries:
        regions["districtmean"] = ee.FeatureCollection(a.boundaries)

    era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").map(
        lambda im: im.expression("(7*l1 + 21*l2 + 72*l3) / 100", {
            "l1": im.select("volumetric_soil_water_layer_1"),
            "l2": im.select("volumetric_soil_water_layer_2"),
            "l3": im.select("volumetric_soil_water_layer_3")}).rename("v")
        .copyProperties(im, ["system:time_start"]))
    smap = ee.ImageCollection("NASA/SMAP/SPL4SMGP/008").select("sm_rootzone")

    os.makedirs(config.EXTERNAL_DIR, exist_ok=True)
    months = pd.date_range(a.start, a.end, freq="MS")
    for kind, region in regions.items():
        for name, coll, scale, daily in [("ERA5Land_0_100cm", era, 9000, False),
                                         ("SMAP_L4_rootzone", smap, 9000, True)]:
            rows = []
            for m0 in months:
                m1 = m0 + pd.offsets.MonthBegin(1)
                days = pd.date_range(m0, m1 - pd.Timedelta(days=1))
                for d in days:
                    dd = ee.Date(d.strftime("%Y-%m-%d"))
                    img = coll.filterDate(dd, dd.advance(1, "day")).mean()
                    if not daily:
                        img = img.select("v")
                    red = img.reduceRegions(region, ee.Reducer.mean(), scale).getInfo()
                    for f in red["features"]:
                        val = f["properties"].get("mean")
                        if val is not None:
                            rows.append(dict(Date=d.strftime("%Y-%m-%d"), District=f["properties"]["District"],
                                             value=val, source=f"{name}_{kind}"))
                print(name, kind, m0.strftime("%Y-%m"), len(rows))
            out = os.path.join(config.EXTERNAL_DIR, f"{name}_{kind}.csv")
            pd.DataFrame(rows).to_csv(out, index=False)
            print("wrote", out)


if __name__ == "__main__":
    main()
