import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import traceback
import json
import plotly.express as px
import pydeck as pdk
from fpdf import FPDF
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

try:
    import xgboost as xgb
except Exception:
    xgb = None

try:
    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter
    GEOPY_AVAILABLE = True
except Exception:
    GEOPY_AVAILABLE = False

st.set_page_config(page_title="Financial Inclusion Dashboard", layout="wide", initial_sidebar_state="expanded")

DATA_PATH = "final_merged_sample.csv"
MODEL_PATH_DEFAULT = "xgb_district_inclusion_sample.pkl"
SAVED_CASES_PATH = "saved_prediction_cases.csv"
EXPORT_FOLDER = "exports"
CACHE_PATH = "coords_cache.csv"
MISMATCH_CSV = "mismatch_report.csv"
MAPPINGS_CSV = "mappings.csv"
DISTRICT_TOPO_PATH = "india_districts_topo.json"
DISTRICT_GEO_PATH = "india_districts.geojson"
STATE_GEO_PATH = "india_states.geojson"

os.makedirs(EXPORT_FOLDER, exist_ok=True)

def safe_rerun():
    try:
        st.experimental_rerun()
    except Exception:
        st.info("Update complete. Please refresh the page (CTRL+R) to reload the updated map.")

css = """
<style>
.stApp { background-color: #0f1720; color: #e6eef8; }
.section-title { font-size:22px; font-weight:700; color:#f8fafc; margin-bottom:6px; }
.footer { color:#9aa7b2; font-size:12px; }
</style>
"""
st.markdown(css, unsafe_allow_html=True)

if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found: {DATA_PATH}. Place it next to app.py.")
    st.stop()

df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

FEATURE_COLS = [
    "literacy_rate",
    "female_literacy_rate",
    "internet_pct",
    "bank_branches_per_100k",
    "pmjdy_accounts_per_1000",
    "poverty_rate_pct",
    "avg_account_balance",
    "urban_pct"
]
for c in FEATURE_COLS:
    if c not in df.columns:
        df[c] = 0.0

target_col = next((c for c in ["inclusion_score", "inclusion_pct", "target"] if c in df.columns), None)
district_col = next((c for c in ["district_name", "district", "District", "district_id"] if c in df.columns), None)
state_col = next((c for c in ["state_name", "state"] if c in df.columns), None)

lat_col = next((c for c in ["latitude", "lat", "Latitude", "LAT", "lat_deg"] if c in df.columns), None)
lon_col = next((c for c in ["longitude", "lon", "Longitude", "LON", "lon_deg"] if c in df.columns), None)

st.sidebar.title("Filters")
search = st.sidebar.text_input("Search district", "")
state_filter = None
if state_col:
    states = sorted(df[state_col].dropna().unique().tolist())
    states.insert(0, "All")
    state_filter = st.sidebar.selectbox("State", states, index=0)

min_incl, max_incl = 0.0, 100.0
if target_col:
    min_incl = float(df[target_col].min())
    max_incl = float(df[target_col].max())
incl_range = st.sidebar.slider("Inclusion score range", min_value=float(min_incl), max_value=float(max_incl), value=(min_incl, max_incl))

df_display = df.copy()
if district_col is None:
    st.error("No district column found in CSV.")
    st.stop()

if state_filter and state_filter != "All":
    df_display = df_display[df_display[state_col] == state_filter]
if search:
    df_display = df_display[df_display[district_col].str.contains(search, case=False, na=False)]
if target_col in df_display.columns:
    df_display = df_display[(df_display[target_col] >= incl_range[0]) & (df_display[target_col] <= incl_range[1])]

st.title("Financial Inclusion Dashboard")
col_a, col_b = st.columns([2,1])
with col_a:
    st.markdown('<div class="section-title">Overview</div>', unsafe_allow_html=True)
with col_b:
    st.markdown('<div class="section-title">Controls</div>', unsafe_allow_html=True)
    top_n = st.number_input("Top N in charts", min_value=5, max_value=50, value=10, step=1)
    model_path_input = st.text_input("Model path (optional)", value=MODEL_PATH_DEFAULT)
    uploaded_model = st.file_uploader("Upload model (.pkl)", type=["pkl","joblib"])

k1,k2,k3,k4 = st.columns(4)
avg_incl = df_display[target_col].mean() if target_col in df_display.columns else np.nan
high_pct = (df_display[target_col] >= 60).mean() * 100 if target_col in df_display.columns else np.nan
low_pct = (df_display[target_col] < 40).mean() * 100 if target_col in df_display.columns else np.nan
avg_internet = df_display["internet_pct"].mean() if "internet_pct" in df_display.columns else np.nan

k1.metric("Avg Inclusion Score", f"{avg_incl:,.2f}")
k2.metric("High Inclusion (%)", f"{high_pct:,.1f}%")
k3.metric("Low Inclusion (%)", f"{low_pct:,.1f}%")
k4.metric("Avg Internet (%)", f"{avg_internet:,.1f}%")

st.markdown("---")
c1,c2 = st.columns(2)
with c1:
    if target_col in df_display.columns:
        fig = px.histogram(df_display, x=target_col, nbins=25, title="Inclusion Score Distribution")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No inclusion score column.")
with c2:
    if "inclusion_label" in df_display.columns:
        counts = df_display["inclusion_label"].value_counts().reset_index()
        counts.columns = ["label","count"]
        fig2 = px.pie(counts, names="label", values="count", title="Inclusion Label Breakdown")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No inclusion_label column.")

st.markdown("### Map / Choropleth")

def try_load_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None
    return None

def topo_to_geojson(topo):
    if not topo or topo.get("type") != "Topology" or "objects" not in topo:
        return None
    object_name = list(topo["objects"].keys())[0]
    geoms = topo["objects"][object_name]["geometries"]
    features = []
    for g in geoms:
        geom_copy = g.get("geometry", g) if isinstance(g, dict) and "geometry" in g else g
        properties = g.get("properties", {}) if isinstance(g, dict) else {}
        features.append({"type":"Feature", "geometry":geom_copy, "properties": properties})
    return {"type":"FeatureCollection", "features": features}

def normalize_name(s):
    if s is None:
        return ""
    return str(s).strip().lower().replace(" district","").replace(" district.","").replace("–","-").replace("�","")

def load_coords_cache():
    if os.path.exists(CACHE_PATH):
        try:
            return pd.read_csv(CACHE_PATH)
        except Exception:
            return pd.DataFrame(columns=["district_key","lat","lon","raw_address"])
    return pd.DataFrame(columns=["district_key","lat","lon","raw_address"])

def save_coords_cache(df_cache):
    df_cache.to_csv(CACHE_PATH, index=False)

def build_district_key(dname, sname):
    if pd.isna(sname) or str(sname).strip() == "":
        return str(dname).strip()
    return f"{str(dname).strip()}, {str(sname).strip()}"

def geocode_unique_places(places, pause_seconds=1.0, max_requests=200):
    geolocator = Nominatim(user_agent="fi_dashboard_geocoder")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=pause_seconds)
    results = []
    count = 0
    for key, label in places.items():
        if count >= max_requests:
            break
        try:
            loc = geocode(label, exactly_one=True, addressdetails=False, timeout=10)
            if loc:
                results.append({"district_key": key, "lat": loc.latitude, "lon": loc.longitude, "raw_address": loc.address})
            else:
                results.append({"district_key": key, "lat": np.nan, "lon": np.nan, "raw_address": ""})
        except Exception:
            results.append({"district_key": key, "lat": np.nan, "lon": np.nan, "raw_address": ""})
        count += 1
    return pd.DataFrame(results)

coords_cache = load_coords_cache()

geo_states_raw = try_load_json(STATE_GEO_PATH)
geo_districts_raw = try_load_json(DISTRICT_GEO_PATH) or try_load_json(DISTRICT_TOPO_PATH)

if geo_districts_raw and geo_districts_raw.get("type") == "Topology":
    geo_districts = topo_to_geojson(geo_districts_raw)
else:
    geo_districts = geo_districts_raw

def find_prop_name(geojson):
    if not geojson or "features" not in geojson or len(geojson["features"])==0:
        return None
    props = geojson["features"][0].get("properties", {})
    candidates = ["district","DISTRICT","DISTRICT_N","DISTRICT_NA","NAME_2","NAME","st_nm","STATE_NAME","st_name","ST_NM"]
    for cand in candidates:
        if cand in props:
            return cand
    keys = list(props.keys())
    return keys[0] if keys else None

def build_aggregate(df_in, join_col):
    if join_col not in df_in.columns:
        return pd.DataFrame()
    agg = df_in.groupby(join_col).agg(inclusion_score_mean=(target_col,"mean"), count=(target_col,"count")).reset_index()
    agg["_join_key"] = agg[join_col].astype(str).map(lambda x: normalize_name(x))
    return agg

if geo_districts is None and geo_states_raw is None and not ("geo_lat" in df_display.columns or (lat_col and lon_col)):
    st.info("No GeoJSON/TopoJSON or point coordinates found. Add india_states.geojson or india_districts_topo.json next to app.py or run Auto-geocode.")
else:
    used_geo = None
    join_col = None
    prop_name = None
    if geo_districts is not None and district_col is not None:
        prop_name = find_prop_name(geo_districts)
        if prop_name:
            for f in geo_districts["features"]:
                val = f.get("properties", {}).get(prop_name, "")
                f["properties"]["_join_key"] = normalize_name(val)
            agg = build_aggregate(df_display, district_col)
            if agg.shape[0] > 0:
                geo_keys = set([f["properties"]["_join_key"] for f in geo_districts["features"] if "properties" in f])
                df_keys = set(agg["_join_key"].astype(str).tolist())
                matched = df_keys.intersection(geo_keys)
                unmatched = sorted(list(df_keys - geo_keys))
                if unmatched:
                    rows = []
                    for u in unmatched:
                        origs = agg[agg["_join_key"]==u][district_col].unique().tolist()
                        rows.append({"geo_key":u,"dataset_examples": ";".join(map(str,origs))})
                    pd.DataFrame(rows).to_csv(MISMATCH_CSV, index=False)
                if len(matched) > 0:
                    used_geo = geo_districts
                    join_col = district_col
    if used_geo is None and geo_states_raw is not None and state_col is not None:
        if geo_states_raw.get("type") == "Topology":
            geo_states = topo_to_geojson(geo_states_raw)
        else:
            geo_states = geo_states_raw
        prop_name_state = find_prop_name(geo_states)
        if prop_name_state:
            for f in geo_states["features"]:
                val = f.get("properties", {}).get(prop_name_state, "")
                f["properties"]["_join_key"] = normalize_name(val)
            agg_state = build_aggregate(df_display, state_col)
            if agg_state.shape[0] > 0:
                geo_keys = set([f["properties"]["_join_key"] for f in geo_states["features"] if "properties" in f])
                df_keys = set(agg_state["_join_key"].astype(str).tolist())
                matched = df_keys.intersection(geo_keys)
                unmatched = sorted(list(df_keys - geo_keys))
                if unmatched:
                    rows = []
                    for u in unmatched:
                        origs = agg_state[agg_state["_join_key"]==u][state_col].unique().tolist()
                        rows.append({"geo_key":u,"dataset_examples": ";".join(map(str,origs))})
                    pd.DataFrame(rows).to_csv(MISMATCH_CSV, index=False)
                if len(matched) > 0:
                    used_geo = geo_states
                    join_col = state_col
    if used_geo is not None and join_col is not None:
        agg = build_aggregate(df_display, join_col)
        if agg.shape[0] == 0:
            st.info("No rows to aggregate for choropleth after filters.")
        else:
            try:
                fig = px.choropleth_mapbox(
                    agg,
                    geojson=used_geo,
                    locations="_join_key",
                    color="inclusion_score_mean",
                    featureidkey="properties._join_key",
                    center={"lat":20.5937,"lon":78.9629},
                    mapbox_style="carto-positron",
                    zoom=4.0,
                    opacity=0.75,
                    color_continuous_scale="RdYlGn",
                    labels={"inclusion_score_mean":"Avg Inclusion"}
                )
                title = "India — District Inclusion" if join_col == district_col else "India — State Inclusion"
                fig.update_layout(margin={"r":0,"t":30,"l":0,"b":0}, height=640, title_text=title)
                st.plotly_chart(fig, use_container_width=True)
                if os.path.exists(MISMATCH_CSV):
                    mdf = pd.read_csv(MISMATCH_CSV)
                    if not mdf.empty:
                        st.warning(f"{len(mdf)} unmatched names found. Download mismatch_report.csv to inspect and fix.")
                        st.download_button("Download mismatch_report.csv", data=mdf.to_csv(index=False).encode("utf-8"), file_name=MISMATCH_CSV, mime="text/csv")
            except Exception:
                st.error("Failed to render choropleth.")
                st.text(traceback.format_exc())
    else:
        group_key = state_col if state_col else district_col
        pts = None
        if "geo_lat" in df_display.columns and "geo_lon" in df_display.columns:
            pts = df_display.dropna(subset=["geo_lat","geo_lon"]).copy()
            latc, lonc = "geo_lat", "geo_lon"
        elif lat_col and lon_col:
            pts = df_display.dropna(subset=[lat_col,lon_col]).copy()
            latc, lonc = lat_col, lon_col
        if pts is None or pts.shape[0]==0:
            st.info("No point coordinates available for fallback bubble heatmap.")
        else:
            agg = pts.groupby(group_key).agg(
                inclusion_score_mean=(target_col,"mean"),
                lat_mean=(latc,"mean"),
                lon_mean=(lonc,"mean"),
                count=(target_col,"count")
            ).reset_index()
            agg["radius"] = (agg["count"].astype(float) / agg["count"].max()) * 30000 + 5000
            layer = pdk.Layer(
                "ScatterplotLayer",
                data=agg,
                get_position=["lon_mean", "lat_mean"],
                get_radius="radius",
                get_fill_color="[255*(1-(inclusion_score_mean/100)), 80, 80, 140]",
                pickable=True,
            )
            vs = pdk.ViewState(latitude=agg["lat_mean"].mean(), longitude=agg["lon_mean"].mean(), zoom=4)
            r = pdk.Deck(layers=[layer], initial_view_state=vs, tooltip={"text": f"{group_key}: {{{group_key}}}\nAvg: {{inclusion_score_mean}}"})
            st.pydeck_chart(r, use_container_width=True)

st.markdown("---")
left,right = st.columns(2)
with left:
    st.subheader("Top / Bottom Districts")
    if target_col in df_display.columns:
        top = df_display.nlargest(top_n, target_col)[[district_col, target_col]]
        bottom = df_display.nsmallest(top_n, target_col)[[district_col, target_col]]
        st.plotly_chart(px.bar(top, x=target_col, y=district_col, orientation="h", title=f"Top {top_n}"), use_container_width=True)
        st.plotly_chart(px.bar(bottom, x=target_col, y=district_col, orientation="h", title=f"Bottom {top_n}"), use_container_width=True)
    else:
        st.info("No inclusion score for top/bottom.")
with right:
    st.subheader("Feature Overview & Heatmap")
    available_feats = [c for c in FEATURE_COLS if c in df_display.columns]
    mean_scaled = pd.Series(dtype=float)
    if available_feats:
        feat_df = df_display[available_feats].fillna(0)
        if feat_df.shape[0] > 0:
            scaler = MinMaxScaler()
            mean_scaled = pd.Series(scaler.fit_transform(feat_df).mean(axis=0), index=available_feats).sort_values(ascending=False)
            st.plotly_chart(px.bar(mean_scaled, x=mean_scaled.values, y=mean_scaled.index, orientation="h", title="Normalized mean"), use_container_width=True)
            if len(available_feats) >= 2 and feat_df.shape[0] > 1:
                corr = feat_df.corr()
                fig_heat = px.imshow(corr, x=corr.columns, y=corr.index, color_continuous_scale="RdBu", zmin=-1, zmax=1, labels={'color':'corr'})
                fig_heat.update_layout(title="Feature Correlation Heatmap", height=420, margin=dict(l=40,r=40,t=40,b=40))
                fig_heat.update_xaxes(tickangle=45)
                st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("No rows after filtering to compute features.")
    else:
        st.info("No feature columns.")

st.markdown("---")
st.subheader("District detail & prediction")
detail,table = st.columns([1,2])
with detail:
    selected_district = st.selectbox("Select district", sorted(df_display[district_col].unique()))
    row = df_display[df_display[district_col] == selected_district].iloc[0]
    if target_col:
        st.metric("Inclusion Score", f"{row[target_col]:.2f}")
    for f in available_feats:
        st.write(f"{f.replace('_',' ').title()}: {row[f]:,.2f}")
with table:
    show_cols = [district_col] + available_feats + ([target_col] if target_col else [])
    st.dataframe(df_display[show_cols].reset_index(drop=True), height=420)

st.markdown("---")
st.subheader("Live Model Prediction Panel")

def xgboost_available():
    return xgb is not None

def load_model_flexible(path):
    if not os.path.exists(path):
        return None, "missing"
    try:
        obj = joblib.load(path)
    except Exception as e:
        return None, f"joblib_err:{repr(e)}"
    if hasattr(obj, "predict"):
        return obj, "predictor_direct"
    if isinstance(obj, dict):
        for k,v in obj.items():
            if hasattr(v, "predict"):
                return v, f"dict_key:{k}"
            if xgboost_available() and isinstance(v, xgb.Booster):
                class BW:
                    def __init__(self,b): self.b=b
                    def predict(self,X_in):
                        if isinstance(X_in,pd.DataFrame): m=xgb.DMatrix(X_in.values)
                        else: m=xgb.DMatrix(np.array(X_in))
                        return self.b.predict(m)
                return BW(v), f"dict_booster:{k}"
        return None, "dict_no_predictor"
    if isinstance(obj,(list,tuple)):
        for i,v in enumerate(obj):
            if hasattr(v,"predict"):
                return v, f"seq_idx:{i}"
            if xgboost_available() and isinstance(v,xgb.Booster):
                class BW2:
                    def __init__(self,b): self.b=b
                    def predict(self,X_in):
                        if isinstance(X_in,pd.DataFrame): m=xgb.DMatrix(X_in.values)
                        else: m=xgb.DMatrix(np.array(X_in))
                        return self.b.predict(m)
                return BW2(v), f"seq_booster:{i}"
        return None, "seq_no_predictor"
    if xgboost_available() and isinstance(obj,xgb.Booster):
        class BW3:
            def __init__(self,b): self.b=b
            def predict(self,X_in):
                if isinstance(X_in,pd.DataFrame): m=xgb.DMatrix(X_in.values)
                else: m=xgb.DMatrix(np.array(X_in))
                return self.b.predict(m)
        return BW3(obj), "native_booster"
    return None, "no_predictor"

def safe_predict(model, X_df):
    X_input = X_df.copy()
    try:
        preds = model.predict(X_input)
        return np.array(preds).ravel()
    except Exception:
        pass
    try:
        if hasattr(model, "get_booster"):
            booster = model.get_booster()
            dmat = xgb.DMatrix(X_input.values)
            preds = booster.predict(dmat)
            return np.array(preds).ravel()
        if hasattr(model, "booster_"):
            booster = model.booster_
            dmat = xgb.DMatrix(X_input.values)
            preds = booster.predict(dmat)
            return np.array(preds).ravel()
        if hasattr(model, "booster"):
            booster = model.booster
            if callable(booster):
                booster = booster()
            if xgboost_available() and isinstance(booster, xgb.Booster):
                dmat = xgb.DMatrix(X_input.values)
                preds = booster.predict(dmat)
                return np.array(preds).ravel()
    except Exception:
        pass
    try:
        if xgboost_available() and isinstance(model, xgb.Booster):
            dmat = xgb.DMatrix(X_input.values)
            preds = model.predict(dmat)
            return np.array(preds).ravel()
    except Exception:
        pass
    try:
        if hasattr(model, "named_steps"):
            preds = model.predict(X_input)
            return np.array(preds).ravel()
    except Exception:
        pass
    raise RuntimeError("safe_predict failed")

model_obj = None
model_status = "no_model"
model_path_to_try = model_path_input or MODEL_PATH_DEFAULT
if uploaded_model is not None:
    tmp_uploaded = os.path.join(".", "uploaded_model.pkl")
    with open(tmp_uploaded, "wb") as f:
        f.write(uploaded_model.getbuffer())
    model_obj, model_status = load_model_flexible(tmp_uploaded)
elif os.path.exists(model_path_to_try):
    model_obj, model_status = load_model_flexible(model_path_to_try)

st.write("Model status:", model_status)
if model_obj is None:
    st.info("No usable model detected. Upload or specify a valid model path.")
else:
    st.success("Model loaded.")
    inputs = {}
    for feat in FEATURE_COLS:
        current_val = float(row.get(feat, 0.0))
        if "pct" in feat or "rate" in feat or "literacy" in feat or "urban" in feat:
            inputs[feat] = st.slider(feat.replace("_"," ").title(), 0, 100, int(current_val))
        else:
            inputs[feat] = st.number_input(feat.replace("_"," ").title(), value=current_val, format="%.2f")
    predict_btn = st.button("Predict Inclusion Score (Live)")
    save_btn = st.button("Save Input → CSV (no prediction)")

    def append_case(case_df):
        if os.path.exists(SAVED_CASES_PATH):
            try:
                existing = pd.read_csv(SAVED_CASES_PATH)
                combined = pd.concat([existing, case_df], ignore_index=True)
                combined.to_csv(SAVED_CASES_PATH, index=False)
            except Exception:
                case_df.to_csv(SAVED_CASES_PATH, index=False)
        else:
            case_df.to_csv(SAVED_CASES_PATH, index=False)

    def df_bytes(df_to_dl):
        return df_to_dl.to_csv(index=False).encode("utf-8")

    if predict_btn:
        X_in = pd.DataFrame([inputs[c] for c in FEATURE_COLS]).T
        X_in.columns = FEATURE_COLS
        try:
            pred = safe_predict(model_obj, X_in)
            score = float(np.array(pred).ravel()[0])
            st.metric("Predicted Inclusion Score", f"{score:.2f}")
            if score < 40:
                st.error("LOW Inclusion")
            elif score < 60:
                st.warning("MEDIUM Inclusion")
            else:
                st.success("HIGH Inclusion")
            time = datetime.now().isoformat()
            rec = {"timestamp": time, "district": selected_district}
            for k,v in inputs.items():
                rec[k] = v
            rec["predicted_inclusion_score"] = score
            rec_df = pd.DataFrame([rec])
            append_case(rec_df)
            st.success(f"Saved case to {SAVED_CASES_PATH}")
            st.download_button("Download last saved case", data=df_bytes(rec_df), file_name="saved_case.csv", mime="text/csv")
        except Exception:
            st.error("Prediction failed.")
            st.text(traceback.format_exc())

    if save_btn:
        time = datetime.now().isoformat()
        rec = {"timestamp": time, "district": selected_district}
        for k,v in inputs.items():
            rec[k] = v
        rec["predicted_inclusion_score"] = ""
        rec_df = pd.DataFrame([rec])
        append_case(rec_df)
        st.success(f"Saved case to {SAVED_CASES_PATH}")
        st.download_button("Download last saved case", data=df_bytes(rec_df), file_name="saved_case.csv", mime="text/csv")

st.markdown("---")
st.subheader("Export / Reports")

def create_pdf_report(case_record, charts, out_path):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Arial", size=14)
    pdf.cell(0, 8, "Financial Inclusion — Prediction Report", ln=1)
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 6, f"Generated: {datetime.now().isoformat()}", ln=1)
    pdf.ln(4)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 6, "Inputs & Metadata:", ln=1)
    pdf.set_font("Courier", size=9)
    for k,v in case_record.items():
        pdf.cell(0, 5, f"{k}: {v}", ln=1)
    pdf.ln(6)
    for c in charts:
        try:
            pdf.image(c, w=170)
            pdf.ln(4)
        except Exception:
            continue
    pdf.output(out_path)

if os.path.exists(SAVED_CASES_PATH):
    saved_df = pd.read_csv(SAVED_CASES_PATH)
    st.write(f"Saved cases: {len(saved_df)}")
    st.dataframe(saved_df.tail(10))
    dl_bytes = saved_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download all saved cases (CSV)", data=dl_bytes, file_name="saved_prediction_cases.csv", mime="text/csv")
else:
    st.info("No saved cases yet.")

filtered_csv = df_display.to_csv(index=False).encode("utf-8")
st.download_button("Export filtered dataset (CSV)", filtered_csv, file_name="filtered_dataset.csv", mime="text/csv")

if st.button("Generate PDF report for most recent saved case"):
    if not os.path.exists(SAVED_CASES_PATH):
        st.error("No saved cases to report on.")
    else:
        try:
            saved = pd.read_csv(SAVED_CASES_PATH)
            last = saved.tail(1).iloc[0].to_dict()
            charts_files = []
            if target_col in df_display.columns:
                figA = px.histogram(df_display, x=target_col, nbins=20, title="Inclusion Distribution")
                fnA = f"chart_{datetime.now().strftime('%Y%m%d%H%M%S')}_dist.png"
                pA = os.path.join(EXPORT_FOLDER, fnA)
                try:
                    figA.write_image(pA, scale=2)
                    charts_files.append(pA)
                except Exception:
                    pass
            if 'mean_scaled' in locals() and not mean_scaled.empty:
                figB = px.bar(mean_scaled, x=mean_scaled.values, y=mean_scaled.index, orientation="h", title="Feature overview")
                fnB = f"chart_{datetime.now().strftime('%Y%m%d%H%M%S')}_feat.png"
                pB = os.path.join(EXPORT_FOLDER, fnB)
                try:
                    figB.write_image(pB, scale=2)
                    charts_files.append(pB)
                except Exception:
                    pass
            outpdf = os.path.join(EXPORT_FOLDER, f"report_{datetime.now().strftime('%Y%m%d%H%M%S')}.pdf")
            create_pdf_report(last, charts_files, outpdf)
            with open(outpdf, "rb") as f:
                st.download_button("Download PDF report", f, file_name=os.path.basename(outpdf), mime="application/pdf")
        except Exception:
            st.error("Failed to generate PDF.")
            st.text(traceback.format_exc())

st.markdown("---")