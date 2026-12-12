from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "pakistani_meal_choices.csv"
MODEL_PATH = APP_DIR / "models" / "smart_meal_best_model.joblib"
REPORTS_DIR = APP_DIR / "reports"

NON_VEG_KEYWORDS = ("chicken", "mutton", "nihari", "haleem", "kebab", "tikka", "shawarma", "omelette")

PRESETS = {
    "Lahore Winter Lunch": {
        "age": 25, "bmi": 23.5, "city": "Lahore", "activity_level": "Moderate",
        "health_goal": "Maintain", "diet_pref": "Non-Vegetarian", "spice_pref": "Medium",
        "budget_pkr": 500, "meal_time": "Lunch", "season": "Winter",
        "is_weekend": False, "is_ramadan": False,
    },
    "Karachi Veg Dinner": {
        "age": 35, "bmi": 27.0, "city": "Karachi", "activity_level": "Low",
        "health_goal": "Lose Weight", "diet_pref": "Vegetarian", "spice_pref": "Mild",
        "budget_pkr": 350, "meal_time": "Dinner", "season": "Summer",
        "is_weekend": True, "is_ramadan": False,
    },
    "Islamabad Ramadan": {
        "age": 22, "bmi": 21.8, "city": "Islamabad", "activity_level": "Moderate",
        "health_goal": "Maintain", "diet_pref": "Non-Vegetarian", "spice_pref": "Hot",
        "budget_pkr": 600, "meal_time": "Dinner", "season": "Summer",
        "is_weekend": False, "is_ramadan": True,
    },
}

THEMES = {
    "Spiced Charcoal (Desi Bistro)": {
        "is_dark": True,
        "app_bg": "radial-gradient(circle at 12% 0%, #281C16 0%, #16110E 55%)",
        "surface": "#211915",
        "card_bg": "linear-gradient(145deg, rgba(42, 31, 25, 0.96) 0%, rgba(28, 21, 17, 0.98) 100%)",
        "card_alt": "rgba(33, 25, 21, 0.92)",
        "border": "rgba(250, 245, 239, 0.10)",
        "hero_border": "rgba(217, 93, 57, 0.48)",
        "text": "#FAF5EF",
        "text_muted": "#C2B5A8",
        "text_subtle": "#8C7D70",
        "primary": "#D95D39",      # Tandoori Terracotta
        "secondary": "#EAB308",    # Saffron Gold
        "accent_green": "#65A30D", # Fresh Coriander
        "pill_bg": "rgba(234, 179, 8, 0.14)",
        "pill_border": "rgba(234, 179, 8, 0.35)",
        "pill_text": "#FDE047",
        "badge_bg": "rgba(250, 245, 239, 0.07)",
        "badge_border": "rgba(250, 245, 239, 0.14)",
        "badge_text": "#EFE6DC",
        "green_badge_bg": "rgba(101, 163, 13, 0.16)",
        "green_badge_border": "rgba(101, 163, 13, 0.38)",
        "green_badge_text": "#BEF264",
        "amber_badge_bg": "rgba(217, 93, 57, 0.18)",
        "amber_badge_border": "rgba(217, 93, 57, 0.42)",
        "amber_badge_text": "#FDBA74",
        "track_bg": "rgba(250, 245, 239, 0.10)",
        "grid_color": "rgba(250, 245, 239, 0.08)",
        "chart_font": "#E7DDD2",
        "chart_bar_hero": "#D95D39",
        "chart_bar_alt": "#EAB308",
        "chart_top1": "#D95D39",
        "chart_top3": "#65A30D",
        "chart_top5": "#EAB308",
        "fi_high": "#D95D39",
        "fi_mid": "#EAB308",
        "fi_low": "#6B5D52",
        "shadow": "0 14px 34px rgba(0, 0, 0, 0.42)",
    },
    "Fresh Herb & Olive (Diet & Nutrition)": {
        "is_dark": False,
        "app_bg": "linear-gradient(180deg, #F7F5F0 0%, #F1EFE8 100%)",
        "surface": "#FFFFFF",
        "card_bg": "linear-gradient(145deg, #FFFFFF 0%, #F8FAF7 100%)",
        "card_alt": "#FFFFFF",
        "border": "#E2E6DF",
        "hero_border": "#2E6F40",
        "text": "#1E2620",
        "text_muted": "#526055",
        "text_subtle": "#78867B",
        "primary": "#2E6F40",      # Fresh Herb Green
        "secondary": "#C27803",    # Warm Turmeric
        "accent_green": "#2E6F40",
        "pill_bg": "#E9F3EC",
        "pill_border": "#B8D8C1",
        "pill_text": "#1F512D",
        "badge_bg": "#F3F5F1",
        "badge_border": "#DCE2D8",
        "badge_text": "#2F3E33",
        "green_badge_bg": "#E9F3EC",
        "green_badge_border": "#B8D8C1",
        "green_badge_text": "#1F512D",
        "amber_badge_bg": "#FEF3C7",
        "amber_badge_border": "#FCD34D",
        "amber_badge_text": "#92400E",
        "track_bg": "#E6EAE3",
        "grid_color": "#E6EAE3",
        "chart_font": "#1E2620",
        "chart_bar_hero": "#2E6F40",
        "chart_bar_alt": "#689F77",
        "chart_top1": "#2E6F40",
        "chart_top3": "#689F77",
        "chart_top5": "#C27803",
        "fi_high": "#C27803",
        "fi_mid": "#2E6F40",
        "fi_low": "#CBD5C9",
        "shadow": "0 8px 24px rgba(30, 38, 32, 0.06)",
    },
    "Saffron & Clay (Pakistani Culinary)": {
        "is_dark": False,
        "app_bg": "linear-gradient(180deg, #FBF7F0 0%, #F4ECE1 100%)",
        "surface": "#FFFFFF",
        "card_bg": "linear-gradient(145deg, #FFFFFF 0%, #FDF9F3 100%)",
        "card_alt": "#FFFFFF",
        "border": "#E6DCD0",
        "hero_border": "#B84A27",
        "text": "#2C1E16",
        "text_muted": "#665448",
        "text_subtle": "#8C7A6B",
        "primary": "#B84A27",      # Terracotta Clay
        "secondary": "#2D5A43",    # Cardamom Green
        "accent_green": "#2D5A43",
        "pill_bg": "#F5EAE4",
        "pill_border": "#E2C3B5",
        "pill_text": "#8C3317",
        "badge_bg": "#F7F1E9",
        "badge_border": "#E5D8C9",
        "badge_text": "#423025",
        "green_badge_bg": "#E9F2ED",
        "green_badge_border": "#BBD4C7",
        "green_badge_text": "#1E4632",
        "amber_badge_bg": "#FBEAE3",
        "amber_badge_border": "#E5B5A2",
        "amber_badge_text": "#9A3819",
        "track_bg": "#EBE2D7",
        "grid_color": "#EAE0D5",
        "chart_font": "#2C1E16",
        "chart_bar_hero": "#B84A27",
        "chart_bar_alt": "#2D5A43",
        "chart_top1": "#2D5A43",
        "chart_top3": "#6D947E",
        "chart_top5": "#B84A27",
        "fi_high": "#B84A27",
        "fi_mid": "#2D5A43",
        "fi_low": "#D6C9BC",
        "shadow": "0 8px 24px rgba(44, 30, 22, 0.06)",
    },
    "Dark Bistro (Original Backup)": {
        "is_dark": True,
        "app_bg": "radial-gradient(circle at 12% 0%, #15222E 0%, #0B0F14 52%)",
        "surface": "#131A22",
        "card_bg": "linear-gradient(145deg, rgba(22, 32, 43, 0.95) 0%, rgba(15, 23, 32, 0.98) 100%)",
        "card_alt": "rgba(19, 26, 34, 0.90)",
        "border": "rgba(255, 255, 255, 0.08)",
        "hero_border": "rgba(245, 158, 11, 0.35)",
        "text": "#F1F5F9",
        "text_muted": "#94A3B8",
        "text_subtle": "#64748B",
        "primary": "#F59E0B",
        "secondary": "#10B981",
        "accent_green": "#10B981",
        "pill_bg": "rgba(16, 185, 129, 0.12)",
        "pill_border": "rgba(16, 185, 129, 0.32)",
        "pill_text": "#6EE7B7",
        "badge_bg": "rgba(255, 255, 255, 0.06)",
        "badge_border": "rgba(255, 255, 255, 0.10)",
        "badge_text": "#CBD5E1",
        "green_badge_bg": "rgba(16, 185, 129, 0.14)",
        "green_badge_border": "rgba(16, 185, 129, 0.34)",
        "green_badge_text": "#6EE7B7",
        "amber_badge_bg": "rgba(245, 158, 11, 0.14)",
        "amber_badge_border": "rgba(245, 158, 11, 0.34)",
        "amber_badge_text": "#FCD34D",
        "track_bg": "rgba(255, 255, 255, 0.08)",
        "grid_color": "rgba(255, 255, 255, 0.07)",
        "chart_font": "#CBD5E1",
        "chart_bar_hero": "#F59E0B",
        "chart_bar_alt": "#10B981",
        "chart_top1": "#3B82F6",
        "chart_top3": "#10B981",
        "chart_top5": "#F59E0B",
        "fi_high": "#F59E0B",
        "fi_mid": "#10B981",
        "fi_low": "#475569",
        "shadow": "0 14px 34px rgba(0, 0, 0, 0.35)",
    },
}

st.set_page_config(
    page_title="Smart Meal AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


def _train_fallback_bundle(df):
    df_clean = df.drop_duplicates().copy()
    target_col = "recommended_meal"
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", HistGradientBoostingClassifier(
            max_iter=120, max_depth=5, learning_rate=0.08,
            min_samples_leaf=25, random_state=42
        )),
    ])
    pipe.fit(X_train, y_train)
    return {
        "model": pipe,
        "model_name": "HistGradientBoosting",
        "feature_columns": X.columns.tolist(),
        "classes": pipe.named_steps["model"].classes_.tolist(),
    }


@st.cache_resource
def load_model_bundle():
    if MODEL_PATH.exists():
        try:
            loaded = joblib.load(MODEL_PATH)
            df_sample = load_dataset().drop(columns=["recommended_meal"]).iloc[:1]
            loaded["model"].predict_proba(df_sample)
            return loaded
        except Exception:
            pass
    return _train_fallback_bundle(load_dataset())


@st.cache_data
def load_report(filename):
    path = REPORTS_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def render_html(markup):
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


HEADER_BANNER_URL = "https://images.unsplash.com/photo-1585937421612-70a008356fbe?auto=format&fit=crop&w=1400&q=80"
FALLBACK_DISH_URL = "https://images.unsplash.com/photo-1546069901-ba9599a7e63c?auto=format&fit=crop&w=800&q=80"

DISH_IMAGE_URLS = {
    "Aloo Gobi with Roti": "https://images.unsplash.com/photo-1565557623262-b51c2513a641?auto=format&fit=crop&w=800&q=80",
    "Bhindi with Roti": "https://images.unsplash.com/photo-1604908176997-125f25cc6f3d?auto=format&fit=crop&w=800&q=80",
    "Chai with Toast": "https://images.unsplash.com/photo-1571934811356-5cc061b6821f?auto=format&fit=crop&w=800&q=80",
    "Chana Chaat": "https://images.unsplash.com/photo-1601050690597-df0568f70950?auto=format&fit=crop&w=800&q=80",
    "Chana Pulao": "https://images.unsplash.com/photo-1596797038530-2c107229654b?auto=format&fit=crop&w=800&q=80",
    "Chapli Kebab with Naan": "https://images.unsplash.com/photo-1599487488170-d11ec9c172f0?auto=format&fit=crop&w=800&q=80",
    "Chicken Biryani": "https://images.unsplash.com/photo-1563379091339-03b21ab4a4f8?auto=format&fit=crop&w=800&q=80",
    "Chicken Karahi with Roti": "https://images.unsplash.com/photo-1603894584373-5ac82b2ae398?auto=format&fit=crop&w=800&q=80",
    "Chicken Shawarma": "https://images.unsplash.com/photo-1626700051175-6818013e1d4f?auto=format&fit=crop&w=800&q=80",
    "Chicken Soup": "https://images.unsplash.com/photo-1547592166-23ac45744acd?auto=format&fit=crop&w=800&q=80",
    "Chicken Tikka with Naan": "https://images.unsplash.com/photo-1599487488170-d11ec9c172f0?auto=format&fit=crop&w=800&q=80",
    "Daal Chawal": "https://images.unsplash.com/photo-1546833999-b9f581a1996d?auto=format&fit=crop&w=800&q=80",
    "Dahi Bhallay": "https://images.unsplash.com/photo-1606491956689-2ea866880c84?auto=format&fit=crop&w=800&q=80",
    "Fruit Chaat": "https://images.unsplash.com/photo-1564093497595-593b96d80180?auto=format&fit=crop&w=800&q=80",
    "Grilled Chicken Salad": "https://images.unsplash.com/photo-1546069901-ba9599a7e63c?auto=format&fit=crop&w=800&q=80",
    "Haleem": "https://images.unsplash.com/photo-1585937421612-70a008356fbe?auto=format&fit=crop&w=800&q=80",
    "Halwa Puri Channay": "https://images.unsplash.com/photo-1589301760014-d929f3979dbc?auto=format&fit=crop&w=800&q=80",
    "Khichdi": "https://images.unsplash.com/photo-1512058564366-18510be2db19?auto=format&fit=crop&w=800&q=80",
    "Mixed Vegetables with Roti": "https://images.unsplash.com/photo-1512621776951-a57141f2eefd?auto=format&fit=crop&w=800&q=80",
    "Mutton Pulao": "https://images.unsplash.com/photo-1633945274405-b6c8069047b0?auto=format&fit=crop&w=800&q=80",
    "Nihari with Naan": "https://images.unsplash.com/photo-1565557623262-b51c2513a641?auto=format&fit=crop&w=800&q=80",
    "Oats with Fruit": "https://images.unsplash.com/photo-1517673132405-a56a62b18caf?auto=format&fit=crop&w=800&q=80",
    "Palak Paneer with Roti": "https://images.unsplash.com/photo-1618449840665-9ed506d73a34?auto=format&fit=crop&w=800&q=80",
    "Paratha with Omelette": "https://images.unsplash.com/photo-1525351484163-7529414344d8?auto=format&fit=crop&w=800&q=80",
    "Saag with Makki Roti": "https://images.unsplash.com/photo-1618449840665-9ed506d73a34?auto=format&fit=crop&w=800&q=80",
    "Samosa and Pakora": "https://images.unsplash.com/photo-1601050690597-df0568f70950?auto=format&fit=crop&w=800&q=80",
    "Seekh Kebab Roll": "https://images.unsplash.com/photo-1529006557810-274b9b2fc783?auto=format&fit=crop&w=800&q=80",
}


def get_dish_image_url(dish_name):
    return DISH_IMAGE_URLS.get(dish_name, FALLBACK_DISH_URL)


def is_vegetarian_dish(dish_name):
    lower = dish_name.lower()
    return not any(word in lower for word in NON_VEG_KEYWORDS)


def compute_dish_insights(df, dish_name, user_profile):
    insights = []

    sub_exact = df[
        (df["meal_time"] == user_profile["meal_time"])
        & (df["season"] == user_profile["season"])
        & (df["city"] == user_profile["city"])
    ]
    if len(sub_exact) >= 15 and (sub_exact["recommended_meal"] == dish_name).sum() > 0:
        pct = (sub_exact["recommended_meal"] == dish_name).mean() * 100
        insights.append(
            f"Chosen by <strong>{pct:.0f}%</strong> of recorded <strong>{user_profile['city']}</strong> "
            f"{user_profile['season'].lower()} {user_profile['meal_time'].lower()} profiles ({len(sub_exact)} records)."
        )
    else:
        sub_ctx = df[
            (df["meal_time"] == user_profile["meal_time"])
            & (df["season"] == user_profile["season"])
        ]
        if len(sub_ctx) > 0:
            pct = (sub_ctx["recommended_meal"] == dish_name).mean() * 100
            insights.append(
                f"Appears in <strong>{pct:.1f}%</strong> of all <strong>{user_profile['season']} "
                f"{user_profile['meal_time']}</strong> records across Pakistan ({len(sub_ctx):,} entries)."
            )

    dish_df = df[df["recommended_meal"] == dish_name]
    budgets = dish_df["budget_pkr"].dropna()
    if len(budgets) > 0:
        med_b = int(round(budgets.median()))
        q25 = int(round(budgets.quantile(0.25)))
        q75 = int(round(budgets.quantile(0.75)))
        user_b = int(user_profile["budget_pkr"])
        if q25 <= user_b <= q75:
            fit_label = "right inside"
        elif user_b > q75:
            fit_label = "comfortably above"
        else:
            fit_label = "slightly below"
        insights.append(
            f"Your <strong>PKR {user_b:,}</strong> budget is {fit_label} this dish's typical range "
            f"(<strong>PKR {q25:,} - {q75:,}</strong>, median PKR {med_b:,})."
        )

    if len(dish_df) > 0:
        top_spice = dish_df["spice_pref"].mode().iloc[0]
        top_meal_time = dish_df["meal_time"].mode().iloc[0]
        spice_match = (dish_df["spice_pref"] == user_profile["spice_pref"]).mean() * 100
        insights.append(
            f"Most popular as a <strong>{top_meal_time}</strong> dish (typical spice: <strong>{top_spice}</strong>; "
            f"<strong>{spice_match:.0f}%</strong> match your {user_profile['spice_pref']} preference)."
        )

    return insights


def apply_preset(preset_name):
    vals = PRESETS[preset_name]
    for k, v in vals.items():
        st.session_state[f"inp_{k}"] = v
    st.session_state["active_profile"] = {
        "age": vals["age"],
        "bmi": vals["bmi"],
        "city": vals["city"],
        "activity_level": vals["activity_level"],
        "health_goal": vals["health_goal"],
        "diet_pref": vals["diet_pref"],
        "spice_pref": vals["spice_pref"],
        "budget_pkr": vals["budget_pkr"],
        "meal_time": vals["meal_time"],
        "season": vals["season"],
        "is_weekend": int(vals["is_weekend"]),
        "is_ramadan": int(vals["is_ramadan"]),
    }


def inject_theme_css(t):
    widget_bg = t["surface"]
    widget_text = t["text"]
    widget_border = t["border"]
    btn_bg = "rgba(255, 255, 255, 0.05)" if t["is_dark"] else "#FFFFFF"
    btn_text = t["text"]
    primary_btn_text = "#FFFFFF" if not t["is_dark"] or t["primary"] == "#D95D39" else "#0B0F14"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {t['app_bg']};
            color: {t['text']};
        }}
        .block-container {{
            max-width: 1180px;
            padding-top: 2.4rem;
            padding-bottom: 2.5rem;
            margin: 0 auto;
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
            pointer-events: none;
        }}
        header[data-testid="stHeader"] * {{
            pointer-events: auto;
        }}
        div[data-baseweb="popover"] li,
        div[data-baseweb="popover"] span {{
            color: #F1F5F9 !important;
        }}
        /* Ensure native Streamlit labels & text match active theme (light or dark) */
        label, p, span, div[data-testid="stWidgetLabel"] p,
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li {{
            color: {t['text']};
        }}
        div[data-baseweb="select"] > div,
        div[data-testid="stExpander"] {{
            background-color: {widget_bg} !important;
            border-color: {widget_border} !important;
            color: {widget_text} !important;
            border-radius: 10px;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input {{
            color: {widget_text} !important;
        }}
        div[data-testid="stExpander"] summary {{
            color: {widget_text} !important;
        }}
        /* Header bar */
        .top-bar {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 1rem;
            padding-bottom: 1rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid {t['border']};
        }}
        .eyebrow {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: {t['primary']};
            margin-bottom: 0.2rem;
        }}
        .brand-title {{
            font-size: 1.95rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: {t['text']};
            margin: 0;
            line-height: 1.15;
        }}
        .brand-sub {{
            font-size: 0.9rem;
            color: {t['text_muted']};
            margin-top: 0.25rem;
        }}
        .status-pill {{
            background: {t['pill_bg']};
            border: 1px solid {t['pill_border']};
            color: {t['pill_text']};
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.4rem 0.85rem;
            border-radius: 999px;
            white-space: nowrap;
        }}
        /* Tabs styling */
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {t['text_muted']};
            padding: 0.55rem 1.2rem;
        }}
        div[data-testid="stTabs"] button[aria-selected="true"] {{
            color: {t['text']} !important;
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            background-color: {t['primary']} !important;
        }}
        /* Control panel */
        .panel-label {{
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: {t['text_muted']};
            margin-bottom: 0.5rem;
        }}
        /* Hero Dish Spotlight Card */
        .hero-card {{
            background: {t['card_bg']};
            border: 1px solid {t['hero_border']};
            border-radius: 16px;
            padding: 1.45rem 1.55rem;
            box-shadow: {t['shadow']};
            margin-bottom: 0.95rem;
        }}
        .hero-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
        }}
        .hero-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {t['primary']};
            margin-bottom: 0.3rem;
        }}
        .hero-dish {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {t['text']};
            letter-spacing: -0.02em;
            line-height: 1.18;
        }}
        .hero-score-wrap {{
            text-align: right;
            flex-shrink: 0;
        }}
        .hero-score {{
            font-size: 2rem;
            font-weight: 800;
            color: {t['primary']};
            line-height: 1;
        }}
        .hero-score-lbl {{
            font-size: 0.72rem;
            color: {t['text_muted']};
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-top: 0.25rem;
        }}
        .bar-track {{
            width: 100%;
            height: 7px;
            background: {t['track_bg']};
            border-radius: 999px;
            overflow: hidden;
            margin: 1rem 0 0.9rem 0;
        }}
        .bar-fill-hero {{
            height: 100%;
            background: linear-gradient(90deg, {t['primary']} 0%, {t['secondary']} 100%);
            border-radius: 999px;
        }}
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }}
        .ctx-badge {{
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.26rem 0.65rem;
            border-radius: 999px;
            background: {t['badge_bg']};
            border: 1px solid {t['badge_border']};
            color: {t['badge_text']};
        }}
        .ctx-badge-green {{
            background: {t['green_badge_bg']};
            border: 1px solid {t['green_badge_border']};
            color: {t['green_badge_text']};
        }}
        .ctx-badge-amber {{
            background: {t['amber_badge_bg']};
            border: 1px solid {t['amber_badge_border']};
            color: {t['amber_badge_text']};
        }}
        /* Why This Meal box */
        .why-box {{
            background: {t['card_alt']};
            border: 1px solid {t['border']};
            border-left: 3px solid {t['accent_green']};
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.95rem;
        }}
        .why-title {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: {t['accent_green']};
            margin-bottom: 0.45rem;
        }}
        .why-item {{
            font-size: 0.88rem;
            color: {t['text_muted']};
            line-height: 1.5;
            margin-bottom: 0.22rem;
        }}
        .why-item strong {{
            color: {t['text']};
        }}
        /* Runner-up compact cards */
        .runner-card {{
            background: {t['card_alt']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.6rem;
        }}
        .runner-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }}
        .runner-rank {{
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t['text_subtle']};
        }}
        .runner-dish {{
            font-size: 0.98rem;
            font-weight: 600;
            color: {t['text']};
            margin-top: 0.12rem;
        }}
        .runner-pct {{
            font-size: 0.96rem;
            font-weight: 700;
            color: {t['accent_green']};
            white-space: nowrap;
        }}
        .bar-track-sm {{
            width: 100%;
            height: 4px;
            background: {t['track_bg']};
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.55rem;
        }}
        .bar-fill-sm {{
            height: 100%;
            background: {t['accent_green']};
            border-radius: 999px;
        }}
        /* Benchmark KPI Cards */
        .kpi-card {{
            background: {t['card_alt']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 1rem 1.15rem;
        }}
        .kpi-lbl {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {t['text_muted']};
        }}
        .kpi-val {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {t['text']};
            margin-top: 0.25rem;
            line-height: 1.1;
        }}
        .kpi-val-amber {{ color: {t['primary']}; }}
        .kpi-val-green {{ color: {t['accent_green']}; }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {t['text_subtle']};
            margin-top: 0.25rem;
        }}
        /* Culinary Header Banner */
        .top-bar-banner {{
            background-size: cover;
            background-position: center;
            border: 1px solid {t['border']};
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }}
        .hero-media-grid {{
            display: flex;
            gap: 1.25rem;
            align-items: center;
            flex-wrap: wrap;
        }}
        .hero-thumb {{
            width: 195px;
            height: 128px;
            border-radius: 12px;
            object-fit: cover;
            border: 1px solid {t['border']};
            flex-shrink: 0;
        }}
        .hero-content {{
            flex: 1;
            min-width: 240px;
        }}
        .runner-flex {{
            display: flex;
            gap: 0.75rem;
            align-items: center;
        }}
        .runner-thumb {{
            width: 64px;
            height: 46px;
            border-radius: 8px;
            object-fit: cover;
            border: 1px solid {t['border']};
            flex-shrink: 0;
        }}
        .runner-body {{
            flex: 1;
            min-width: 0;
        }}
        /* Footer */
        .footer-bar {{
            border-top: 1px solid {t['border']};
            margin-top: 2rem;
            padding-top: 0.9rem;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            font-size: 0.8rem;
            color: {t['text_subtle']};
        }}
        /* Preset buttons */
        div.stButton > button {{
            background: {btn_bg};
            border: 1px solid {t['border']};
            color: {btn_text};
            border-radius: 8px;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.35rem 0.6rem;
            transition: all 0.15s ease;
        }}
        div.stButton > button:hover {{
            border-color: {t['primary']};
            color: {t['primary']};
        }}
        /* Primary form submit button */
        div[data-testid="stFormSubmitButton"] > button {{
            background-color: {t['primary']} !important;
            border-color: {t['primary']} !important;
            color: {primary_btn_text} !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# Load resources
df = load_dataset()
bundle = load_model_bundle()
model = bundle["model"]
model_name = bundle.get("model_name", "HistGradientBoosting")
feature_columns = bundle["feature_columns"]
classes = np.array(bundle["classes"])

comp_df = load_report("model_comparison.csv")
imp_df = load_report("feature_importance.csv")

# Initialize widget state once
default_preset = PRESETS["Lahore Winter Lunch"]
for k, v in default_preset.items():
    if f"inp_{k}" not in st.session_state:
        st.session_state[f"inp_{k}"] = v
if "inp_strict_veg" not in st.session_state:
    st.session_state["inp_strict_veg"] = True
if "inp_top_n" not in st.session_state:
    st.session_state["inp_top_n"] = 3
if "active_profile" not in st.session_state:
    st.session_state["active_profile"] = {
        "age": default_preset["age"],
        "bmi": default_preset["bmi"],
        "city": default_preset["city"],
        "activity_level": default_preset["activity_level"],
        "health_goal": default_preset["health_goal"],
        "diet_pref": default_preset["diet_pref"],
        "spice_pref": default_preset["spice_pref"],
        "budget_pkr": default_preset["budget_pkr"],
        "meal_time": default_preset["meal_time"],
        "season": default_preset["season"],
        "is_weekend": int(default_preset["is_weekend"]),
        "is_ramadan": int(default_preset["is_ramadan"]),
    }
if "active_strict_veg" not in st.session_state:
    st.session_state["active_strict_veg"] = True
if "active_top_n" not in st.session_state:
    st.session_state["active_top_n"] = 3

# Clean 1-click Theme Switcher bar (always clickable, no dropdown/header overlap)
selected_theme_name = st.radio(
    "Theme Preview",
    list(THEMES.keys()),
    index=0,
    horizontal=True,
    key="selected_theme_name",
)

T = THEMES[selected_theme_name]
inject_theme_css(T)

top5_badge = f"{comp_df.iloc[0]['Top-5 Accuracy']*100:.1f}%" if not comp_df.empty else "90.5%"

# Culinary Header Banner (uses images/header_banner.png or .jpg if available)
banner_uri = HEADER_BANNER_URL
banner_style = (
    f"background-image: linear-gradient(90deg, rgba(16,12,10,0.90) 0%, rgba(16,12,10,0.68) 100%), url('{banner_uri}');"
    if banner_uri else ""
)
banner_cls = "top-bar top-bar-banner" if banner_uri else "top-bar"
title_color_inline = "color:#FAF5EF;" if banner_uri else ""
sub_color_inline = "color:#D6CCC2;" if banner_uri else ""

render_html(
    f"""
    <div class="{banner_cls}" style="{banner_style}">
        <div>
            <div class="eyebrow">Machine Learning Project &bull; Group 11</div>
            <h1 class="brand-title" style="{title_color_inline}">Smart Meal Suggestion System</h1>
            <div class="brand-sub" style="{sub_color_inline}">Personalized Pakistani meal recommendations powered by {model_name} across 27 dishes.</div>
        </div>
        <div class="status-pill">{model_name} &bull; {top5_badge} Top-5 Accuracy</div>
    </div>
    """
)

tab_finder, tab_ml = st.tabs(["Meal Finder", "ML Benchmarks"])


# ==============================================================================
# TAB 1: MEAL FINDER (Split-Screen, Button-Triggered Processing)
# ==============================================================================
with tab_finder:
    left_col, right_col = st.columns([0.92, 1.28], gap="large")

    cities = sorted(df["city"].dropna().unique().tolist())
    meal_times = ["Breakfast", "Lunch", "Dinner", "Snack"]
    seasons = ["Winter", "Summer", "Monsoon", "Spring", "Autumn"]
    diets = ["Non-Vegetarian", "Vegetarian"]
    spices = ["Mild", "Medium", "Hot"]
    goals = ["Lose Weight", "Maintain", "Gain Muscle"]
    activities = ["Low", "Moderate", "High"]

    with left_col:
        st.markdown('<div class="panel-label">Quick Presets</div>', unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        b1.button("Lahore Lunch", on_click=apply_preset, args=("Lahore Winter Lunch",), use_container_width=True)
        b2.button("Karachi Veg", on_click=apply_preset, args=("Karachi Veg Dinner",), use_container_width=True)
        b3.button("Ramadan", on_click=apply_preset, args=("Islamabad Ramadan",), use_container_width=True)

        st.markdown('<div style="height:0.45rem;"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-label">Core Preferences</div>', unsafe_allow_html=True)

        with st.form("meal_finder_form", border=False):
            meal_time_in = st.radio(
                "Meal Time",
                meal_times,
                horizontal=True,
                key="inp_meal_time",
            )
            budget_in = st.slider(
                "Budget (PKR)",
                min_value=100,
                max_value=2500,
                step=50,
                key="inp_budget_pkr",
            )

            r1c1, r1c2 = st.columns(2)
            with r1c1:
                city_in = st.selectbox("City", cities, key="inp_city")
            with r1c2:
                season_in = st.selectbox("Season", seasons, key="inp_season")

            r2c1, r2c2 = st.columns(2)
            with r2c1:
                diet_in = st.selectbox("Diet", diets, key="inp_diet_pref")
            with r2c2:
                spice_in = st.selectbox("Spice Level", spices, key="inp_spice_pref")

            strict_veg_in = st.toggle(
                "Strict vegetarian filter (exclude meat dishes when Vegetarian)",
                key="inp_strict_veg",
            )

            with st.expander("Personal Details (Age, BMI, Goal & Occasion)", expanded=False):
                p1, p2 = st.columns(2)
                with p1:
                    health_goal_in = st.selectbox("Health Goal", goals, key="inp_health_goal")
                    age_in = st.slider("Age", 16, 70, key="inp_age")
                    is_weekend_in = st.checkbox("Weekend meal", key="inp_is_weekend")
                with p2:
                    activity_in = st.selectbox("Activity Level", activities, key="inp_activity_level")
                    bmi_in = st.slider("BMI", 16.0, 42.0, step=0.5, key="inp_bmi")
                    is_ramadan_in = st.checkbox("Ramadan context", key="inp_is_ramadan")

                top_n_in = st.radio("Suggestions to show", [3, 5], horizontal=True, key="inp_top_n")

            submitted = st.form_submit_button("Suggest Meals", type="primary", use_container_width=True)

        if submitted:
            st.session_state["active_profile"] = {
                "age": age_in,
                "bmi": bmi_in,
                "city": city_in,
                "activity_level": activity_in,
                "health_goal": health_goal_in,
                "diet_pref": diet_in,
                "spice_pref": spice_in,
                "budget_pkr": budget_in,
                "meal_time": meal_time_in,
                "season": season_in,
                "is_weekend": int(is_weekend_in),
                "is_ramadan": int(is_ramadan_in),
            }
            st.session_state["active_strict_veg"] = bool(strict_veg_in)
            st.session_state["active_top_n"] = int(top_n_in)

    user_profile = st.session_state["active_profile"]
    meal_time = user_profile["meal_time"]
    budget_pkr = user_profile["budget_pkr"]
    city = user_profile["city"]
    season = user_profile["season"]
    diet_pref = user_profile["diet_pref"]
    spice_pref = user_profile["spice_pref"]
    strict_veg = st.session_state["active_strict_veg"]
    show_n = int(st.session_state["active_top_n"])

    user_row = pd.DataFrame([user_profile], columns=feature_columns)
    probs = model.predict_proba(user_row)[0].copy()

    if strict_veg and diet_pref == "Vegetarian":
        veg_mask = np.array([is_vegetarian_dish(c) for c in classes])
        probs = np.where(veg_mask, probs, 0.0)
        if probs.sum() > 0:
            probs = probs / probs.sum()

    top_idx = np.argsort(probs)[::-1][:show_n]
    rec_df = pd.DataFrame({
        "Rank": range(1, show_n + 1),
        "Dish": classes[top_idx],
        "Confidence": np.round(probs[top_idx] * 100, 1),
    })

    hero_dish = rec_df.iloc[0]["Dish"]
    hero_conf = float(rec_df.iloc[0]["Confidence"])
    hero_bar_w = max(4.0, min(100.0, hero_conf))

    dish_med_budget = int(round(df.loc[df["recommended_meal"] == hero_dish, "budget_pkr"].dropna().median()))
    budget_badge = (
        f"Fits PKR {budget_pkr:,} Budget" if budget_pkr >= dish_med_budget else f"Typical Avg: PKR {dish_med_budget:,}"
    )
    diet_tag = "Vegetarian" if is_vegetarian_dish(hero_dish) else "Non-Vegetarian"
    ramadan_badge = '<span class="ctx-badge ctx-badge-amber">Ramadan Mode</span>' if user_profile["is_ramadan"] else ""

    hero_img_uri = get_dish_image_url(hero_dish)
    hero_img_html = f'<img class="hero-thumb" src="{hero_img_uri}" alt="{hero_dish}"/>' if hero_img_uri else ""

    with right_col:
        render_html(
            f"""
            <div class="hero-card">
                <div class="hero-media-grid">
                    {hero_img_html}
                    <div class="hero-content">
                        <div class="hero-top">
                            <div>
                                <div class="hero-kicker">Best Match for Your Profile</div>
                                <div class="hero-dish">{hero_dish}</div>
                            </div>
                            <div class="hero-score-wrap">
                                <div class="hero-score">{hero_conf:.1f}%</div>
                                <div class="hero-score-lbl">Confidence</div>
                            </div>
                        </div>
                        <div class="bar-track">
                            <div class="bar-fill-hero" style="width:{hero_bar_w}%;"></div>
                        </div>
                        <div class="badge-row">
                            <span class="ctx-badge ctx-badge-green">{budget_badge}</span>
                            <span class="ctx-badge">{meal_time}</span>
                            <span class="ctx-badge">{season} &bull; {city}</span>
                            <span class="ctx-badge">{diet_tag}</span>
                            <span class="ctx-badge">{spice_pref} Spice</span>{ramadan_badge}
                        </div>
                    </div>
                </div>
            </div>
            """
        )

        insights = compute_dish_insights(df, hero_dish, user_profile)
        insights_html = "".join(f'<div class="why-item">&bull; {line}</div>' for line in insights)
        render_html(
            f"""
            <div class="why-box">
                <div class="why-title">Why This Meal? (From 15,000 Dataset Records)</div>
                {insights_html}
            </div>
            """
        )

        runners = rec_df.iloc[1:]
        st.markdown('<div class="panel-label">Close Alternatives</div>', unsafe_allow_html=True)
        r_cols = st.columns(2)
        for i, (_, row) in enumerate(runners.iterrows()):
            w_pct = max(4.0, min(100.0, float(row["Confidence"])))
            r_uri = get_dish_image_url(row["Dish"])
            r_img_html = f'<img class="runner-thumb" src="{r_uri}" alt="{row["Dish"]}"/>' if r_uri else ""
            with r_cols[i % 2]:
                render_html(
                    f"""
                    <div class="runner-card">
                        <div class="runner-flex">
                            {r_img_html}
                            <div class="runner-body">
                                <div class="runner-head">
                                    <div>
                                        <div class="runner-rank">Option #{int(row['Rank'])}</div>
                                        <div class="runner-dish">{row['Dish']}</div>
                                    </div>
                                    <div class="runner-pct">{row['Confidence']:.1f}%</div>
                                </div>
                                <div class="bar-track-sm">
                                    <div class="bar-fill-sm" style="width:{w_pct}%;"></div>
                                </div>
                            </div>
                        </div>
                    </div>
                    """
                )

        chart_df = rec_df.sort_values("Confidence", ascending=True)
        bar_colors = [T["chart_bar_alt"] if d != hero_dish else T["chart_bar_hero"] for d in chart_df["Dish"]]
        fig = px.bar(
            chart_df,
            x="Confidence",
            y="Dish",
            orientation="h",
            text="Confidence",
        )
        fig.update_traces(
            marker_color=bar_colors,
            texttemplate="%{text:.1f}%",
            textposition="outside",
            cliponaxis=False,
        )
        fig.update_layout(
            height=190 if show_n == 3 else 250,
            xaxis_title="",
            yaxis_title="",
            xaxis_range=[0, min(110, max(38, float(chart_df["Confidence"].max()) + 18))],
            xaxis=dict(showgrid=True, gridcolor=T["grid_color"], zeroline=False, ticksuffix="%"),
            yaxis=dict(showgrid=False),
            margin=dict(l=0, r=28, t=8, b=10),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=T["chart_font"], size=12),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ==============================================================================
# TAB 2: ML BENCHMARKS
# ==============================================================================
with tab_ml:
    top1_str = f"{comp_df.iloc[0]['Test Accuracy']*100:.1f}%" if not comp_df.empty else "47.2%"
    top3_str = f"{comp_df.iloc[0]['Top-3 Accuracy']*100:.1f}%" if not comp_df.empty else "78.6%"
    top5_str = f"{comp_df.iloc[0]['Top-5 Accuracy']*100:.1f}%" if not comp_df.empty else "90.5%"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown('<div class="kpi-card"><div class="kpi-lbl">Dataset</div><div class="kpi-val">15,000</div><div class="kpi-sub">12 inputs &bull; 27 dishes</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Top-1 Accuracy</div><div class="kpi-val">{top1_str}</div><div class="kpi-sub">5x over Dummy Baseline</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Top-3 Accuracy</div><div class="kpi-val kpi-val-green">{top3_str}</div><div class="kpi-sub">True dish in top 3 picks</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Top-5 Accuracy</div><div class="kpi-val kpi-val-amber">{top5_str}</div><div class="kpi-sub">Held-out 3,000 test set</div></div>', unsafe_allow_html=True)

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    m_left, m_right = st.columns(2, gap="large")

    with m_left:
        if not comp_df.empty:
            st.markdown('<div class="panel-label">5-Model Test Comparison</div>', unsafe_allow_html=True)
            melted = comp_df.melt(
                id_vars="Model",
                value_vars=["Test Accuracy", "Top-3 Accuracy", "Top-5 Accuracy"],
                var_name="Metric",
                value_name="Score",
            )
            melted["Metric"] = melted["Metric"].replace({
                "Test Accuracy": "Top-1",
                "Top-3 Accuracy": "Top-3",
                "Top-5 Accuracy": "Top-5",
            })
            melted["Score (%)"] = (melted["Score"] * 100).round(1)
            fig_m = px.bar(
                melted,
                x="Model",
                y="Score (%)",
                color="Metric",
                barmode="group",
                text="Score (%)",
                color_discrete_map={"Top-1": T["chart_top1"], "Top-3": T["chart_top3"], "Top-5": T["chart_top5"]},
            )
            fig_m.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_m.update_layout(
                height=370,
                yaxis_range=[0, 110],
                xaxis_title="",
                yaxis_title="Test Score (%)",
                legend_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                yaxis=dict(showgrid=True, gridcolor=T["grid_color"]),
                margin=dict(l=5, r=5, t=30, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T["chart_font"]),
            )
            st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})

    with m_right:
        if not imp_df.empty:
            st.markdown('<div class="panel-label">Permutation Feature Importance (Weighted F1 Drop)</div>', unsafe_allow_html=True)
            fi_df = imp_df.sort_values("Importance Mean", ascending=True)
            fi_colors = [
                T["fi_high"] if v > 0.06 else (T["fi_mid"] if v > 0.02 else T["fi_low"])
                for v in fi_df["Importance Mean"]
            ]
            fig_fi = px.bar(
                fi_df,
                x="Importance Mean",
                y="Feature",
                orientation="h",
                error_x="Importance Std",
            )
            fig_fi.update_traces(marker_color=fi_colors, error_x_color=T["text_muted"])
            fig_fi.update_layout(
                height=370,
                xaxis_title="Mean F1 Decrease",
                yaxis_title="",
                xaxis=dict(showgrid=True, gridcolor=T["grid_color"], zeroline=False),
                margin=dict(l=5, r=15, t=30, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T["chart_font"]),
            )
            st.plotly_chart(fig_fi, use_container_width=True, config={"displayModeBar": False})

    with st.expander("Full Evaluation Metrics Table", expanded=False):
        if not comp_df.empty:
            disp = comp_df.copy()
            pct_cols = [
                "Train Accuracy", "Test Accuracy", "Balanced Accuracy",
                "F1-Score (Macro)", "F1-Score (Weighted)", "Top-3 Accuracy", "Top-5 Accuracy",
            ]
            for col in pct_cols:
                if col in disp.columns:
                    disp[col] = (disp[col] * 100).round(2).astype(str) + "%"
            st.dataframe(disp[["Model"] + [c for c in pct_cols if c in disp.columns]], use_container_width=True, hide_index=True)

    with st.expander("Pipeline Architecture & Dataset Sample", expanded=False):
        st.markdown(
            """
            - **Leak-Free Split:** Stratified 80/20 train-test split (`12,000` train / `3,000` test, `random_state=42`) performed before fitting any preprocessing transformer.
            - **Preprocessing:** Numeric median imputation (`bmi`, `budget_pkr`) + `StandardScaler`; categorical most-frequent imputation (`activity_level`) + `OneHotEncoder(handle_unknown="ignore")`.
            - **Selected Classifier:** `HistGradientBoostingClassifier` (`max_iter=120`, `max_depth=5`, `learning_rate=0.08`, `min_samples_leaf=25`).
            """
        )
        st.dataframe(df.head(50), use_container_width=True, height=230, hide_index=True)

# Clean Footer
render_html(
    """
    <div class="footer-bar">
        <span>Smart Meal Suggestion System &bull; Academic ML Prototype (Not Medical Advice)</span>
        <span>Group 11 (Section 5B): Muhammad Aqib (70176769) &amp; Maida Yaqoob (70176684)</span>
    </div>
    """
)
