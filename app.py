import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Myanmar Property Price Estimator",
    page_icon="🏠",
    layout="wide",
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
.main-title {
    font-size: 2.6rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}
.sub-title {
    font-size: 1rem;
    color: #9aa4b2;
    margin-bottom: 1.2rem;
}
.section-title {
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: 0.8rem;
    margin-bottom: 0.8rem;
}
.card {
    background: linear-gradient(135deg, #111827 0%, #0b1220 100%);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.18);
}
.metric-card {
    background: linear-gradient(135deg, #101826 0%, #0b1220 100%);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 16px 18px;
    min-height: 120px;
}
.metric-label {
    color: #9aa4b2;
    font-size: 0.95rem;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 1.9rem;
    font-weight: 800;
    color: white;
}
.metric-sub {
    font-size: 0.9rem;
    color: #9aa4b2;
    margin-top: 0.35rem;
}
.badge-green {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(34,197,94,0.15);
    color: #4ade80;
    font-weight: 700;
    font-size: 0.9rem;
    border: 1px solid rgba(34,197,94,0.35);
}
.badge-yellow {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(250,204,21,0.12);
    color: #facc15;
    font-weight: 700;
    font-size: 0.9rem;
    border: 1px solid rgba(250,204,21,0.30);
}
.badge-blue {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(59,130,246,0.12);
    color: #60a5fa;
    font-weight: 700;
    font-size: 0.9rem;
    border: 1px solid rgba(59,130,246,0.30);
}
.small-note {
    color: #9aa4b2;
    font-size: 0.92rem;
    margin-top: 0.6rem;
    margin-bottom: 0.4rem;
}
hr.soft {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.08);
    margin: 1rem 0 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# MODEL REGISTRY
# =========================================================
MODEL_REGISTRY = {
    ("Yangon", "Landed House"): {
        "model": "yangon_landed_house_production_model.pkl",
        "meta": "yangon_landed_house_production_metadata.json",
    },
    ("Yangon", "Apartment"): {
        "model": "yangon_apartment_production_model.pkl",
        "meta": "yangon_apartment_production_metadata.json",
    },
    ("Yangon", "Vacant Land"): {
        "model": "yangon_vacant_land_production_model.pkl",
        "meta": "yangon_vacant_land_production_metadata.json",
    },
    ("Mandalay", "Landed House"): {
        "model": "mandalay_landed_house_production_model.pkl",
        "meta": "mandalay_landed_house_production_metadata.json",
    },
    ("Mandalay", "Vacant Land"): {
        "model": "mandalay_vacant_land_production_model.pkl",
        "meta": "mandalay_vacant_land_production_metadata.json",
    },
    ("Pyin Oo Lwin", "Landed House"): {
        "model": "pyinoolwin_landed_house_production_model.pkl",
        "meta": "pyinoolwin_landed_house_production_metadata.json",
    },
    ("Pyin Oo Lwin", "Vacant Land"): {
        "model": "pyinoolwin_vacant_land_production_model.pkl",
        "meta": "pyinoolwin_vacant_land_production_metadata.json",
    },
}
# =========================================================
# APRIL 2026 VALIDATION FACTORS
# =========================================================
VALIDATION_FACTOR_REGISTRY = {
    ("Yangon", "Landed House"): 1.0842,
    ("Yangon", "Apartment"): 1.2121,
    ("Yangon", "Vacant Land"): 1.2557,
    ("Mandalay", "Landed House"): 1.0496,
    ("Mandalay", "Vacant Land"): 0.9297,
    ("Pyin Oo Lwin", "Landed House"): 0.9623,
    ("Pyin Oo Lwin", "Vacant Land"): 0.9987,
}

VALIDATION_NOTE_REGISTRY = {
    ("Yangon", "Landed House"): "April 2026 validation: mild upward drift",
    ("Yangon", "Apartment"): "April 2026 validation: strong upward drift",
    ("Yangon", "Vacant Land"): "April 2026 validation: strongest upward drift",
    ("Mandalay", "Landed House"): "April 2026 validation: mild upward drift",
    ("Mandalay", "Vacant Land"): "April 2026 validation: slight downward drift",
    ("Pyin Oo Lwin", "Landed House"): "April 2026 validation: slight downward drift",
    ("Pyin Oo Lwin", "Vacant Land"): "April 2026 validation: near-zero drift",
}

PROPERTY_OPTIONS = {
    "Yangon": ["Landed House", "Apartment", "Vacant Land"],
    "Mandalay": ["Landed House", "Vacant Land"],
    "Pyin Oo Lwin": ["Landed House", "Vacant Land"],
}
LOOKUP_REGISTRY = {
    ("Yangon", "Landed House"): {
        "township": "yangon_landed_township_lookup.csv",
        "township_grant": "yangon_landed_township_grant_lookup.csv",
        "township_road": "yangon_landed_township_road_lookup.csv",
        "township_plotband": "yangon_landed_township_plotband_lookup.csv",
    },
    ("Mandalay", "Landed House"): {
        "township": "mandalay_landed_township_lookup.csv",
        "township_grant": "mandalay_landed_township_grant_lookup.csv",
        "township_road": "mandalay_landed_township_road_lookup.csv",
        "township_plotband": "mandalay_landed_township_plotband_lookup.csv",
    },
    ("Pyin Oo Lwin", "Landed House"): {
        "township": "pyinoolwin_landed_township_lookup.csv",
        "township_grant": "pyinoolwin_landed_township_grant_lookup.csv",
        "township_road": "pyinoolwin_landed_township_road_lookup.csv",
        "township_plotband": "pyinoolwin_landed_township_plotband_lookup.csv",
    },
    ("Yangon", "Vacant Land"): {
        "township": "yangon_vacant_township_lookup.csv",
        "township_grant": "yangon_vacant_township_grant_lookup.csv",
        "township_road": "yangon_vacant_township_road_lookup.csv",
        "township_plotband": "yangon_vacant_township_plotband_lookup.csv",
    },
    ("Mandalay", "Vacant Land"): {
        "township": "mandalay_vacant_township_lookup.csv",
        "township_grant": "mandalay_vacant_township_grant_lookup.csv",
        "township_road": "mandalay_vacant_township_road_lookup.csv",
        "township_plotband": "mandalay_vacant_township_plotband_lookup.csv",
    },
    ("Pyin Oo Lwin", "Vacant Land"): {
        "township": "pyinoolwin_vacant_township_lookup.csv",
        "township_grant": "pyinoolwin_vacant_township_grant_lookup.csv",
        "township_road": "pyinoolwin_vacant_township_road_lookup.csv",
        "township_plotband": "pyinoolwin_vacant_township_plotband_lookup.csv",
    },
}
# =========================================================
# LABEL MAPPERS
# =========================================================
YES_NO_OPTIONS = ["Yes", "No"]
GRANT_OPTIONS = ["Grant Land", "Non-Grant Land"]
SECURITY_OPTIONS = ["Normal", "Security"]

BUILDING_TYPE_OPTIONS = [
    "Reinforced Concrete Building",
    "Timber-framed building with brick infill walls",
    "Steel Structure Building",
    "RC",
]

def normalize_yes_no_for_model(value: str) -> str:
    if str(value).strip().lower() in ["yes", "1", "true"]:
        return "1"
    return "0"

def normalize_grant_for_model(value: str) -> str:
    if str(value).strip().lower() in ["grant land", "grant", "1", "true"]:
        return "1"
    return "0"

def pretty_grant_from_model(value) -> str:
    if str(value).strip() == "1":
        return "Grant Land"
    return "Non-Grant Land"

def pretty_yes_no_from_model(value) -> str:
    if str(value).strip() == "1":
        return "Yes"
    return "No"

# =========================================================
# HELPERS
# =========================================================
@st.cache_resource
def load_model_and_meta(model_path: str, meta_path: str):
    model = joblib.load(model_path)
    with open(meta_path, "r") as f:
        meta = json.load(f)
    return model, meta

def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default

def road_class(x):
    if pd.isna(x):
        return "Unknown"
    if x >= 60:
        return "Very_Wide"
    if x >= 40:
        return "Wide"
    if x >= 20:
        return "Standard"
    return "Narrow"

def plot_band(x):
    if pd.isna(x):
        return "Unknown"
    if x < 2000:
        return "Small"
    if x < 4000:
        return "Medium"
    if x < 8000:
        return "Large"
    return "Very_Large"

def size_band(x):
    if pd.isna(x):
        return "Unknown"
    if x < 500:
        return "Small"
    if x < 1000:
        return "Medium"
    if x < 1500:
        return "Large"
    return "Very_Large"

def get_top_townships(meta: dict):
    return meta.get("top_townships", [])

def get_township_group(township: str, meta: dict):
    top_townships = get_top_townships(meta)
    return township if township in top_townships else "Other"

def is_high_end(meta: dict, land_price_sqft, plot_sqft):
    land_thr = meta.get("high_end_land_price_threshold", None)
    plot_thr = meta.get("high_end_plot_threshold", None)

    if land_thr is None or plot_thr is None:
        return False

    if pd.isna(land_price_sqft) or pd.isna(plot_sqft):
        return False

    return (land_price_sqft >= land_thr) and (plot_sqft >= plot_thr)

def estimate_price(model, meta, row_dict):
    feature_cols = meta["production_features"]
    numeric_features = meta["production_numeric_features"]
    categorical_features = meta["production_categorical_features"]

    row = pd.DataFrame([row_dict])

    for col in feature_cols:
        if col not in row.columns:
            row[col] = np.nan

    row = row[feature_cols].copy()

    for col in numeric_features:
        if col in row.columns:
            row[col] = pd.to_numeric(row[col], errors="coerce")

    for col in categorical_features:
        if col in row.columns:
            row[col] = row[col].astype(str)

    pred_log = model.predict(row)[0]
    base_price = float(np.exp(pred_log))

    land_price_sqft = safe_float(row_dict.get("land_price_sqft"))
    plot_sqft = safe_float(row_dict.get("plot_sqft"))

    high_end_flag = is_high_end(meta, land_price_sqft, plot_sqft)

    normal_band = float(meta.get("normal_band_pct", 20.0))
    high_end_band = float(meta.get("high_end_band_pct", 25.0))
    band_pct = high_end_band if high_end_flag else normal_band

    low_price = base_price * (1 - band_pct / 100)
    high_price = base_price * (1 + band_pct / 100)

    validation_factor = get_validation_factor(
        meta.get("city", ""),
        meta.get("property_type", "")
    )

    adjusted_price = base_price * validation_factor
    adjusted_low_price = low_price * validation_factor
    adjusted_high_price = high_price * validation_factor

    return {
        "base_price": base_price,
        "low_price": low_price,
        "high_price": high_price,
        "adjusted_price": adjusted_price,
        "adjusted_low_price": adjusted_low_price,
        "adjusted_high_price": adjusted_high_price,
        "validation_factor": validation_factor,
        "validation_note": get_validation_note(
            meta.get("city", ""),
            meta.get("property_type", "")
        ),
        "band_pct": band_pct,
        "high_end_flag": high_end_flag,
        "input_row": row,
    }

def make_landed_row(
    township,
    cbd_miles,
    road_width_ft,
    security,
    main_area_minutes,
    land_price_sqft,
    grant_status,
    plot_sqft,
    builtup_sqft,
    year_built,
    building_age,
    electricity,
    water_supply,
    car_parking,
    bedrooms,
    bathrooms,
    storey,
    building_type,
    meta,
):
    ratio = np.nan
    if plot_sqft and plot_sqft != 0 and builtup_sqft is not None:
        ratio = builtup_sqft / plot_sqft

    land_flag = "Improved_House"
    if pd.notna(ratio) and (ratio < 0.35 or building_age > 20):
        land_flag = "Land_Dominant"

    return {
        "Township": township,
        "township_group": get_township_group(township, meta),
        "cbd_miles": cbd_miles,
        "road_width_ft": road_width_ft,
        "road_class": road_class(road_width_ft),
        "main_area_minutes": main_area_minutes,
        "security": security,
        "land_price_sqft": land_price_sqft,
        "grant_status": normalize_grant_for_model(grant_status),
        "plot_sqft": plot_sqft,
        "builtup_sqft": builtup_sqft,
        "year_built": year_built,
        "building_age": building_age,
        "electricity": normalize_yes_no_for_model(electricity),
        "water_supply": normalize_yes_no_for_model(water_supply),
        "car_parking": car_parking,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "storey": storey,
        "building_type": building_type,
        "plot_band": plot_band(plot_sqft),
        "builtup_plot_ratio": ratio,
        "land_dominant_flag": land_flag,
    }

def make_apartment_row(
    township,
    cbd_miles,
    security,
    main_area_minutes,
    size_ft2,
    year_built,
    building_age,
    bedrooms,
    bathrooms,
    floor_level,
    elevator,
    meta,
):
    size_per_bedroom = np.nan
    if bedrooms and bedrooms > 0:
        size_per_bedroom = size_ft2 / bedrooms

    return {
        "Township": township,
        "township_group": get_township_group(township, meta),
        "cbd_miles": cbd_miles,
        "main_area_minutes": main_area_minutes,
        "security": security,
        "size_ft2": size_ft2,
        "year_built": year_built,
        "building_age": building_age,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floor_level": floor_level,
        "elevator": normalize_yes_no_for_model(elevator),
        "size_per_bedroom": size_per_bedroom,
        "size_band": size_band(size_ft2),
    }

def make_vacant_land_row(
    township,
    cbd_miles,
    road_width_ft,
    main_area_minutes,
    land_price_sqft,
    grant_status,
    plot_sqft,
    meta,
):
    return {
        "Township": township,
        "township_group": get_township_group(township, meta),
        "cbd_miles": cbd_miles,
        "road_width_ft": road_width_ft,
        "road_class": road_class(road_width_ft),
        "main_area_minutes": main_area_minutes,
        "land_price_sqft": land_price_sqft,
        "grant_status": normalize_grant_for_model(grant_status),
        "plot_sqft": plot_sqft,
        "plot_band": plot_band(plot_sqft),
    }

def render_metric_card(label: str, value: str, subtitle: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_badge(text: str, kind: str = "blue"):
    class_name = {
        "green": "badge-green",
        "yellow": "badge-yellow",
        "blue": "badge-blue",
    }.get(kind, "badge-blue")
    st.markdown(f'<span class="{class_name}">{text}</span>', unsafe_allow_html=True)
    
def get_validation_factor(city: str, property_type: str) -> float:
    return float(VALIDATION_FACTOR_REGISTRY.get((city, property_type), 1.0))

def get_validation_note(city: str, property_type: str) -> str:
    return VALIDATION_NOTE_REGISTRY.get((city, property_type), "No validation note available")

@st.cache_data
def load_lookup_csv(path: str):
    return pd.read_csv(path)


def get_global_median_from_lookup(df_lookup: pd.DataFrame, default_value: float = 100000.0):
    if "global_median_land_price_sqft" in df_lookup.columns and len(df_lookup) > 0:
        val = pd.to_numeric(df_lookup["global_median_land_price_sqft"], errors="coerce").dropna()
        if len(val) > 0:
            return float(val.iloc[0])
    return float(default_value)


def estimate_land_price_from_lookup(city, property_type, township, grant_status, road_width_ft, plot_sqft):
    lookup_info = LOOKUP_REGISTRY.get((city, property_type), None)
    if lookup_info is None:
        return 100000.0, "default_fallback"

    township_df = load_lookup_csv(lookup_info["township"])
    township_grant_df = load_lookup_csv(lookup_info["township_grant"])
    township_road_df = load_lookup_csv(lookup_info["township_road"])
    township_plotband_df = load_lookup_csv(lookup_info["township_plotband"])

    global_median = get_global_median_from_lookup(township_df, default_value=100000.0)

    road_bucket = road_class(road_width_ft)
    plot_bucket = plot_band(plot_sqft)

    vals = []

    tg = township_grant_df[
        (township_grant_df["Township"] == township) &
        (township_grant_df["grant_status"] == grant_status)
    ]
    if len(tg) > 0:
        vals.append(float(tg["median_land_price_sqft"].iloc[0]))

    tr = township_road_df[
        (township_road_df["Township"] == township) &
        (township_road_df["road_class"] == road_bucket)
    ]
    if len(tr) > 0:
        vals.append(float(tr["median_land_price_sqft"].iloc[0]))

    tp = township_plotband_df[
        (township_plotband_df["Township"] == township) &
        (township_plotband_df["plot_band"] == plot_bucket)
    ]
    if len(tp) > 0:
        vals.append(float(tp["median_land_price_sqft"].iloc[0]))

    if len(vals) >= 2:
        return float(np.mean(vals)), "township_multi_proxy"

    if len(tg) > 0:
        return float(tg["median_land_price_sqft"].iloc[0]), "township_grant"

    if len(tr) > 0:
        return float(tr["median_land_price_sqft"].iloc[0]), "township_road"

    if len(tp) > 0:
        return float(tp["median_land_price_sqft"].iloc[0]), "township_plotband"

    tt = township_df[township_df["Township"] == township]
    if len(tt) > 0:
        return float(tt["median_land_price_sqft"].iloc[0]), "township"

    return float(global_median), "global_median"


def pretty_land_lookup_source(source_code: str) -> str:
    mapping = {
        "township_multi_proxy": "Township Market Estimate",
        "township_grant": "Township + Grant Estimate",
        "township_road": "Township + Road Estimate",
        "township_plotband": "Township + Plot Size Estimate",
        "township": "Township Estimate",
        "global_median": "Citywide Market Estimate",
        "default_fallback": "Default Estimate",
    }
    return mapping.get(str(source_code), str(source_code))

# =========================================================
# HEADER
# =========================================================
st.markdown('<div class="main-title">Myanmar Property Price Estimator</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="sub-title">Indicative valuation tool for Yangon, Mandalay, and Pyin Oo Lwin based on Sept 2025 model baseline with April 2026 validation adjustment</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="small-note">Pre-Launch Version — This tool provides indicative property value estimates based on a Sept 2025 model baseline and April 2026 validation adjustment. It is not a live transaction price.</div>',
    unsafe_allow_html=True
)
# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("Model Navigator")
city = st.sidebar.selectbox("Select City", ["Yangon", "Mandalay", "Pyin Oo Lwin"])
property_type = st.sidebar.selectbox("Select Property Type", PROPERTY_OPTIONS[city])

model_info = MODEL_REGISTRY[(city, property_type)]
model, meta = load_model_and_meta(model_info["model"], model_info["meta"])

st.sidebar.markdown("---")
st.sidebar.subheader("Model Details")
st.sidebar.write(f"**City:** {city}")
st.sidebar.write(f"**Property Type:** {property_type}")
st.sidebar.write(f"**Normal Band:** ±{float(meta.get('normal_band_pct', 0)):.2f}%")
if "high_end_band_pct" in meta:
    st.sidebar.write(f"**High-End Band:** ±{float(meta.get('high_end_band_pct', 0)):.2f}%")
st.sidebar.write(f"**Top Townships:** {len(meta.get('top_townships', []))}")
if property_type in ["Landed House", "Vacant Land"]:
    st.sidebar.markdown("**Land Rate Input:** Auto-estimated")
if property_type in ["Landed House", "Vacant Land"]:
    st.sidebar.markdown(
        '<div class="small-note">Land rate is automatically estimated from local market patterns.</div>',
        unsafe_allow_html=True
    )
else:
    st.sidebar.markdown("**Land Rate Input:** Not required")
top_townships = get_top_townships(meta)
township_options = top_townships if len(top_townships) > 0 else ["Other"]

# =========================================================
# TOP SUMMARY
# =========================================================
top1, top2, top3 = st.columns(3)

with top1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("**Selected City**")
    st.write(city)
    st.markdown('</div>', unsafe_allow_html=True)

with top2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("**Selected Property Type**")
    st.write(property_type)
    st.markdown('</div>', unsafe_allow_html=True)

with top3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("**April 2026 Validation Factor**")
    st.write(f"{get_validation_factor(city, property_type):.4f}")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<hr class="soft">', unsafe_allow_html=True)

# =========================================================
# FORMS
# =========================================================
if property_type == "Landed House":
    st.markdown(f'<div class="section-title">{city} Landed House Input Form</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        township = st.selectbox("Township", township_options)
        cbd_miles = st.number_input("CBD Distance (miles)", min_value=0.0, value=5.0, step=0.1)
        road_width_ft = st.number_input("Road Width (ft)", min_value=0.0, value=20.0, step=5.0)
        main_area_minutes = st.number_input("Main Area Access (minutes)", min_value=0.0, value=10.0, step=1.0)
        plot_sqft = st.number_input("Plot Size (sqft)", min_value=1.0, value=2400.0, step=100.0)
        builtup_sqft = st.number_input("Built-up Area (sqft)", min_value=0.0, value=1800.0, step=100.0)
        year_built = st.number_input("Year Built", min_value=1900, max_value=2100, value=2018, step=1)
        building_age = st.number_input("Building Age (years)", min_value=0.0, value=7.0, step=1.0)

    with c2:
        security = st.selectbox("Security", SECURITY_OPTIONS)
        grant_status = st.selectbox("Grant Status", GRANT_OPTIONS)
        electricity = st.selectbox("Electricity", YES_NO_OPTIONS)
        water_supply = st.selectbox("Water Supply", YES_NO_OPTIONS)
        car_parking = st.number_input("Car Parking", min_value=0.0, value=2.0, step=1.0)
        bedrooms = st.number_input("Bedrooms", min_value=0.0, value=3.0, step=1.0)
        bathrooms = st.number_input("Bathrooms", min_value=0.0, value=3.0, step=1.0)
        storey = st.number_input("Storey", min_value=0.0, value=2.0, step=1.0)
        building_type = st.selectbox("Building Type", BUILDING_TYPE_OPTIONS)

    if st.button(f"Estimate {city} Landed House Value", use_container_width=True):
        estimated_land_price_sqft, land_lookup_source = estimate_land_price_from_lookup(
            city=city,
            property_type="Landed House",
            township=township,
            grant_status=grant_status,
            road_width_ft=road_width_ft,
            plot_sqft=plot_sqft,
        )

        row_dict = make_landed_row(
            township=township,
            cbd_miles=cbd_miles,
            road_width_ft=road_width_ft,
            security=security,
            main_area_minutes=main_area_minutes,
            land_price_sqft=estimated_land_price_sqft,
            grant_status=grant_status,
            plot_sqft=plot_sqft,
            builtup_sqft=builtup_sqft,
            year_built=year_built,
            building_age=building_age,
            electricity=electricity,
            water_supply=water_supply,
            car_parking=car_parking,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            storey=storey,
            building_type=building_type,
            meta=meta,
        )

        result = estimate_price(model, meta, row_dict)

        st.markdown('<hr class="soft">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Estimated Property Value</div>', unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        with r1:
            render_metric_card("Model Baseline Estimate", f"{result['base_price']:,.0f} MMK", "Sept 2025 model baseline")
        with r2:
            render_metric_card("Baseline Lower Range", f"{result['low_price']:,.0f} MMK", "Indicative lower bound")
        with r3:
            render_metric_card("Baseline Upper Range", f"{result['high_price']:,.0f} MMK", "Indicative upper bound")

        st.markdown("<br>", unsafe_allow_html=True)

        r4, r5, r6 = st.columns(3)
        with r4:
            render_metric_card("Adjusted Estimate", f"{result['adjusted_price']:,.0f} MMK", "April 2026 validation adjusted")
        with r5:
            render_metric_card("Adjusted Lower Range", f"{result['adjusted_low_price']:,.0f} MMK", "Adjusted lower bound")
        with r6:
            render_metric_card("Adjusted Upper Range", f"{result['adjusted_high_price']:,.0f} MMK", "Adjusted upper bound")

        st.markdown("<br>", unsafe_allow_html=True)

        i1, i2, i3, i4 = st.columns([1, 1, 1.4, 1.2])
        with i1:
            render_badge(f"Estimated Range: ±{result['band_pct']:.2f}%", "blue")
        with i2:
            if result["high_end_flag"]:
                render_badge("Premium Property Range", "green")
            else:
                render_badge("Standard Property Range", "yellow")
        with i3:
            render_badge(
                f"Land Rate: {estimated_land_price_sqft:,.0f} MMK/sqft ({pretty_land_lookup_source(land_lookup_source)})",
                "blue"
            )
        with i4:
            render_badge(f"Validation Factor: {result['validation_factor']:.4f}", "blue")

        st.markdown(
            f"<div class='small-note'>{result['validation_note']}. This tool provides an indicative valuation baseline, not a live transaction price.</div>",
            unsafe_allow_html=True
        )

        with st.expander("Model Inputs Used"):
            display_row = result["input_row"].copy()
            if "land_price_sqft" in display_row.columns:
                display_row = display_row.rename(columns={"land_price_sqft": "estimated_land_price_sqft"})
            if "grant_status" in display_row.columns:
                display_row["grant_status"] = display_row["grant_status"].apply(pretty_grant_from_model)
            if "electricity" in display_row.columns:
                display_row["electricity"] = display_row["electricity"].apply(pretty_yes_no_from_model)
            if "water_supply" in display_row.columns:
                display_row["water_supply"] = display_row["water_supply"].apply(pretty_yes_no_from_model)
            st.dataframe(display_row, use_container_width=True)
elif property_type == "Apartment":
    st.markdown(f'<div class="section-title">{city} Apartment Input Form</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        township = st.selectbox("Township", township_options)
        cbd_miles = st.number_input("CBD Distance (miles)", min_value=0.0, value=6.8, step=0.1)
        main_area_minutes = st.number_input("Main Area Access (minutes)", min_value=0.0, value=1.0, step=1.0)
        size_ft2 = st.number_input("Property Size (sqft)", min_value=1.0, value=900.0, step=50.0)
        year_built = st.number_input("Year Built", min_value=1900, max_value=2100, value=2018, step=1)
        building_age = st.number_input("Building Age (years)", min_value=0.0, value=8.0, step=1.0)

    with c2:
        security = st.selectbox("Security", SECURITY_OPTIONS)
        bedrooms = st.number_input("Bedrooms", min_value=0.0, value=3.0, step=1.0)
        bathrooms = st.number_input("Bathrooms", min_value=0.0, value=2.0, step=1.0)
        floor_level = st.number_input("Floor Level", min_value=0.0, value=5.0, step=1.0)
        elevator = st.selectbox("Elevator", YES_NO_OPTIONS)

    if st.button(f"Estimate {city} Apartment Value", use_container_width=True):
        row_dict = make_apartment_row(
            township=township,
            cbd_miles=cbd_miles,
            security=security,
            main_area_minutes=main_area_minutes,
            size_ft2=size_ft2,
            year_built=year_built,
            building_age=building_age,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            floor_level=floor_level,
            elevator=elevator,
            meta=meta,
        )

        result = estimate_price(model, meta, row_dict)

        st.markdown('<hr class="soft">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Estimated Property Value</div>', unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        with r1:
            render_metric_card("Model Baseline Estimate", f"{result['base_price']:,.0f} MMK", "Sept 2025 model baseline")
        with r2:
            render_metric_card("Baseline Lower Range", f"{result['low_price']:,.0f} MMK", "Indicative lower bound")
        with r3:
            render_metric_card("Baseline Upper Range", f"{result['high_price']:,.0f} MMK", "Indicative upper bound")

        st.markdown("<br>", unsafe_allow_html=True)

        r4, r5, r6 = st.columns(3)
        with r4:
            render_metric_card("Adjusted Estimate", f"{result['adjusted_price']:,.0f} MMK", "April 2026 validation adjusted")
        with r5:
            render_metric_card("Adjusted Lower Range", f"{result['adjusted_low_price']:,.0f} MMK", "Adjusted lower bound")
        with r6:
            render_metric_card("Adjusted Upper Range", f"{result['adjusted_high_price']:,.0f} MMK", "Adjusted upper bound")

        st.markdown("<br>", unsafe_allow_html=True)

        i1, i2, i3 = st.columns([1, 1, 1.2])
        with i1:
            render_badge(f"Estimated Range: ±{result['band_pct']:.2f}%", "blue")
        with i2:
            if result["high_end_flag"]:
                render_badge("Premium Property Range", "green")
            else:
                render_badge("Standard Property Range", "yellow")
        with i3:
            render_badge(f"Validation Factor: {result['validation_factor']:.4f}", "blue")

        st.markdown(
            f"<div class='small-note'>{result['validation_note']}. This tool provides an indicative valuation baseline, not a live transaction price.</div>",
            unsafe_allow_html=True
        )

        with st.expander("Model Inputs Used"):
            display_row = result["input_row"].copy()
            if "elevator" in display_row.columns:
                display_row["elevator"] = display_row["elevator"].apply(pretty_yes_no_from_model)
            st.dataframe(display_row, use_container_width=True)

elif property_type == "Vacant Land":
    st.markdown(f'<div class="section-title">{city} Vacant Land Input Form</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        township = st.selectbox("Township", township_options)
        cbd_miles = st.number_input("CBD Distance (miles)", min_value=0.0, value=6.0, step=0.1)
        road_width_ft = st.number_input("Road Width (ft)", min_value=0.0, value=40.0, step=5.0)
        main_area_minutes = st.number_input("Main Area Access (minutes)", min_value=0.0, value=10.0, step=1.0)

    with c2:
        grant_status = st.selectbox("Grant Status", GRANT_OPTIONS)
        plot_sqft = st.number_input("Plot Size (sqft)", min_value=1.0, value=2400.0, step=100.0)

    if st.button(f"Estimate {city} Vacant Land Value", use_container_width=True):
        estimated_land_price_sqft, land_lookup_source = estimate_land_price_from_lookup(
            city=city,
            property_type="Vacant Land",
            township=township,
            grant_status=grant_status,
            road_width_ft=road_width_ft,
            plot_sqft=plot_sqft,
        )

        row_dict = make_vacant_land_row(
            township=township,
            cbd_miles=cbd_miles,
            road_width_ft=road_width_ft,
            main_area_minutes=main_area_minutes,
            land_price_sqft=estimated_land_price_sqft,
            grant_status=grant_status,
            plot_sqft=plot_sqft,
            meta=meta,
        )

        result = estimate_price(model, meta, row_dict)

        st.markdown('<hr class="soft">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Estimated Property Value</div>', unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        with r1:
            render_metric_card("Model Baseline Estimate", f"{result['base_price']:,.0f} MMK", "Sept 2025 model baseline")
        with r2:
            render_metric_card("Baseline Lower Range", f"{result['low_price']:,.0f} MMK", "Indicative lower bound")
        with r3:
            render_metric_card("Baseline Upper Range", f"{result['high_price']:,.0f} MMK", "Indicative upper bound")

        st.markdown("<br>", unsafe_allow_html=True)

        r4, r5, r6 = st.columns(3)
        with r4:
            render_metric_card("Adjusted Estimate", f"{result['adjusted_price']:,.0f} MMK", "April 2026 validation adjusted")
        with r5:
            render_metric_card("Adjusted Lower Range", f"{result['adjusted_low_price']:,.0f} MMK", "Adjusted lower bound")
        with r6:
            render_metric_card("Adjusted Upper Range", f"{result['adjusted_high_price']:,.0f} MMK", "Adjusted upper bound")

        st.markdown("<br>", unsafe_allow_html=True)

        i1, i2, i3, i4 = st.columns([1, 1, 1.4, 1.2])
        with i1:
            render_badge(f"Estimated Range: ±{result['band_pct']:.2f}%", "blue")
        with i2:
            if result["high_end_flag"]:
                render_badge("Premium Property Range", "green")
            else:
                render_badge("Standard Property Range", "yellow")
        with i3:
            render_badge(
                f"Land Rate: {estimated_land_price_sqft:,.0f} MMK/sqft ({pretty_land_lookup_source(land_lookup_source)})",
                "blue"
            )
        with i4:
            render_badge(f"Validation Factor: {result['validation_factor']:.4f}", "blue")

        st.markdown('<hr class="soft">', unsafe_allow_html=True)
        st.markdown(
            '<div class="small-note">Built for multi-city indicative property valuation using tuned production models and April 2026 validation adjustments.</div>',
            unsafe_allow_html=True
        )
        
        with st.expander("Model Inputs Used"):
            display_row = result["input_row"].copy()
            if "land_price_sqft" in display_row.columns:
                display_row = display_row.rename(columns={"land_price_sqft": "estimated_land_price_sqft"})
            if "grant_status" in display_row.columns:
                display_row["grant_status"] = display_row["grant_status"].apply(pretty_grant_from_model)
            st.dataframe(display_row, use_container_width=True)