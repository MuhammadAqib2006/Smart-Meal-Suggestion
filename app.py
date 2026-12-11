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

st.set_page_config(
    page_title="Smart Meal Suggestion System",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1080px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        margin: 0 auto;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    .eyebrow {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #B84A27;
        margin-bottom: 0.25rem;
    }
    .page-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1F2933;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }
    .page-subtitle {
        font-size: 0.98rem;
        color: #52606D;
        margin-top: 0.4rem;
        margin-bottom: 1.2rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E0D8;
        border-radius: 10px;
        padding: 1rem 1.15rem;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #616E7C;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #1E4D3B;
        line-height: 1.15;
    }
    .kpi-value-accent {
        color: #B84A27;
    }
    .result-row {
        background: #FFFFFF;
        border: 1px solid #E5E0D8;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.55rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .result-row-top {
        border-left: 4px solid #1E4D3B;
        background: #F4F8F6;
    }
    .result-rank {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #7B8794;
    }
    .result-dish {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1F2933;
        margin-top: 0.1rem;
    }
    .result-pct {
        font-size: 1rem;
        font-weight: 700;
        color: #1E4D3B;
    }
    .result-pct-top {
        color: #B84A27;
    }
    .section-note {
        font-size: 0.85rem;
        color: #616E7C;
        margin-top: 0.4rem;
    }
    .footer-line {
        border-top: 1px solid #E5E0D8;
        margin-top: 2.5rem;
        padding-top: 1rem;
        font-size: 0.82rem;
        color: #7B8794;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        font-size: 0.95rem;
        font-weight: 600;
        padding: 0.5rem 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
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
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    return _train_fallback_bundle(load_dataset())


@st.cache_data
def load_report(filename):
    path = REPORTS_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def is_vegetarian_dish(dish_name):
    lower = dish_name.lower()
    return not any(word in lower for word in NON_VEG_KEYWORDS)


df = load_dataset()
bundle = load_model_bundle()
model = bundle["model"]
model_name = bundle.get("model_name", "HistGradientBoosting")
feature_columns = bundle["feature_columns"]
classes = np.array(bundle["classes"])

comp_df = load_report("model_comparison.csv")
imp_df = load_report("feature_importance.csv")

# Clean Minimal Header
st.markdown('<div class="eyebrow">Machine Learning Project | Group 11</div>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">Smart Meal Suggestion System</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-subtitle">Supervised multi-class recommendation across 27 Pakistani dishes using 12 personal and meal context inputs.</div>',
    unsafe_allow_html=True,
)

tab_rec, tab_model, tab_data = st.tabs(["Meal Recommender", "Model & Insights", "Dataset & Scope"])


# ==============================================================================
# TAB 1: MEAL RECOMMENDER (Clean, Uncluttered Live Demo)
# ==============================================================================
with tab_rec:
    presets = {
        "Lahore Winter Lunch": {
            "age": 25, "bmi": 23.5, "city": "Lahore", "activity_level": "Moderate",
            "health_goal": "Maintain", "diet_pref": "Non-Vegetarian", "spice_pref": "Medium",
            "budget_pkr": 500, "meal_time": "Lunch", "season": "Winter",
            "is_weekend": 0, "is_ramadan": 0,
        },
        "Karachi Veg Dinner": {
            "age": 35, "bmi": 27.0, "city": "Karachi", "activity_level": "Low",
            "health_goal": "Lose Weight", "diet_pref": "Vegetarian", "spice_pref": "Mild",
            "budget_pkr": 350, "meal_time": "Dinner", "season": "Summer",
            "is_weekend": 1, "is_ramadan": 0,
        },
        "Islamabad Ramadan": {
            "age": 22, "bmi": 21.8, "city": "Islamabad", "activity_level": "Moderate",
            "health_goal": "Maintain", "diet_pref": "Non-Vegetarian", "spice_pref": "Hot",
            "budget_pkr": 600, "meal_time": "Dinner", "season": "Summer",
            "is_weekend": 0, "is_ramadan": 1,
        },
    }

    if "selected_preset" not in st.session_state:
        st.session_state["selected_preset"] = presets["Lahore Winter Lunch"]

    p_col_lbl, p1, p2, p3 = st.columns([1.1, 1.3, 1.3, 1.3])
    p_col_lbl.markdown("<div style='padding-top:0.45rem; font-size:0.86rem; color:#616E7C; font-weight:600;'>Sample profiles:</div>", unsafe_allow_html=True)
    for col, (label, vals) in zip([p1, p2, p3], presets.items()):
        if col.button(label, use_container_width=True):
            st.session_state["selected_preset"] = vals

    cur = st.session_state["selected_preset"]
    cities = sorted(df["city"].dropna().unique().tolist())
    activities = ["Low", "Moderate", "High"]
    goals = ["Lose Weight", "Maintain", "Gain Muscle"]
    diets = ["Non-Vegetarian", "Vegetarian"]
    spices = ["Mild", "Medium", "Hot"]
    meal_times = ["Breakfast", "Lunch", "Dinner", "Snack"]
    seasons = ["Winter", "Summer", "Monsoon", "Spring", "Autumn"]

    with st.form("recommender_form", border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            meal_time = st.selectbox("Meal Time", meal_times, index=meal_times.index(cur["meal_time"]))
            budget_pkr = st.slider("Budget (PKR)", 100, 2500, int(cur["budget_pkr"]), step=50)
            spice_pref = st.selectbox("Spice Preference", spices, index=spices.index(cur["spice_pref"]))
            season = st.selectbox("Season", seasons, index=seasons.index(cur["season"]))

        with c2:
            city = st.selectbox("City", cities, index=cities.index(cur["city"]))
            diet_pref = st.selectbox("Diet Preference", diets, index=diets.index(cur["diet_pref"]))
            health_goal = st.selectbox("Health Goal", goals, index=goals.index(cur["health_goal"]))
            activity_level = st.selectbox("Activity Level", activities, index=activities.index(cur["activity_level"]))

        with c3:
            age = st.slider("Age", 16, 70, int(cur["age"]))
            bmi = st.slider("BMI", 16.0, 42.0, float(cur["bmi"]), step=0.5)
            is_weekend = st.checkbox("Weekend meal", value=bool(cur["is_weekend"]))
            is_ramadan = st.checkbox("Ramadan context", value=bool(cur["is_ramadan"]))

        opt_left, opt_mid, opt_right = st.columns([1.2, 2.0, 1.3])
        with opt_left:
            top_n = st.radio("Suggestions", [3, 5], horizontal=True, index=0)
        with opt_mid:
            strict_veg = st.checkbox("Enforce vegetarian filter", value=True)
        with opt_right:
            st.form_submit_button("Suggest Meals", type="primary", use_container_width=True)

    user_row = pd.DataFrame([{
        "age": age, "bmi": bmi, "city": city, "activity_level": activity_level,
        "health_goal": health_goal, "diet_pref": diet_pref, "spice_pref": spice_pref,
        "budget_pkr": budget_pkr, "meal_time": meal_time, "season": season,
        "is_weekend": int(is_weekend), "is_ramadan": int(is_ramadan),
    }], columns=feature_columns)

    probs = model.predict_proba(user_row)[0].copy()
    if strict_veg and diet_pref == "Vegetarian":
        mask = np.array([is_vegetarian_dish(c) for c in classes])
        probs = np.where(mask, probs, 0.0)
        if probs.sum() > 0:
            probs = probs / probs.sum()

    top_idx = np.argsort(probs)[::-1][:top_n]
    rec_df = pd.DataFrame({
        "Rank": range(1, top_n + 1),
        "Dish": classes[top_idx],
        "Confidence": np.round(probs[top_idx] * 100, 2),
    })

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    left_res, right_res = st.columns([1.05, 1.2], gap="large")

    with left_res:
        st.markdown(f"**Top {top_n} Recommended Dishes**")
        for _, row in rec_df.iterrows():
            is_top = int(row["Rank"]) == 1
            row_cls = "result-row result-row-top" if is_top else "result-row"
            pct_cls = "result-pct result-pct-top" if is_top else "result-pct"
            rank_txt = "Best Match" if is_top else f"Option #{int(row['Rank'])}"
            st.markdown(
                f"""
                <div class="{row_cls}">
                    <div>
                        <div class="result-rank">{rank_txt}</div>
                        <div class="result-dish">{row['Dish']}</div>
                    </div>
                    <div class="{pct_cls}">{row['Confidence']:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_res:
        st.markdown("**Model Confidence Distribution**")
        chart_df = rec_df.sort_values("Confidence", ascending=True)
        bar_colors = ["#1E4D3B" if d != rec_df.iloc[0]["Dish"] else "#B84A27" for d in chart_df["Dish"]]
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
            height=265 if top_n == 3 else 330,
            xaxis_title="Confidence (%)",
            yaxis_title="",
            xaxis_range=[0, min(108, max(35, float(chart_df["Confidence"].max()) + 16))],
            xaxis=dict(showgrid=True, gridcolor="#EAE6DF", zeroline=False),
            yaxis=dict(showgrid=False),
            margin=dict(l=5, r=30, t=10, b=30),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1F2933"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown(
        f'<div class="section-note">Active model: <strong>{model_name}</strong>. '
        'Confidence scores reflect learned patterns from pakistani_meal_choices.csv and are for academic demonstration, not clinical diet advice.</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# TAB 2: MODEL & INSIGHTS (Clean Benchmark + Feature Importance)
# ==============================================================================
with tab_model:
    top1_str = f"{comp_df.iloc[0]['Test Accuracy']*100:.1f}%" if not comp_df.empty else "47.2%"
    top3_str = f"{comp_df.iloc[0]['Top-3 Accuracy']*100:.1f}%" if not comp_df.empty else "78.6%"
    top5_str = f"{comp_df.iloc[0]['Top-5 Accuracy']*100:.1f}%" if not comp_df.empty else "90.5%"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown('<div class="kpi-card"><div class="kpi-label">Dataset Size</div><div class="kpi-value">15,000</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Top-1 Accuracy</div><div class="kpi-value">{top1_str}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card"><div class="kpi-label">Top-3 Accuracy</div><div class="kpi-value">{top3_str}</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><div class="kpi-label">Top-5 Accuracy</div><div class="kpi-value kpi-value-accent">{top5_str}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    m_left, m_right = st.columns(2, gap="large")

    with m_left:
        if not comp_df.empty:
            st.markdown("**5-Model Test Benchmark (Top-1, Top-3 & Top-5)**")
            melted = comp_df.melt(
                id_vars="Model",
                value_vars=["Test Accuracy", "Top-3 Accuracy", "Top-5 Accuracy"],
                var_name="Metric",
                value_name="Score",
            )
            melted["Metric"] = melted["Metric"].replace({"Test Accuracy": "Top-1 Acc", "Top-3 Accuracy": "Top-3 Acc", "Top-5 Accuracy": "Top-5 Acc"})
            melted["Score (%)"] = (melted["Score"] * 100).round(1)
            fig_m = px.bar(
                melted,
                x="Model",
                y="Score (%)",
                color="Metric",
                barmode="group",
                text="Score (%)",
                color_discrete_map={"Top-1 Acc": "#1E4D3B", "Top-3 Acc": "#4B7F6A", "Top-5 Acc": "#B84A27"},
            )
            fig_m.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_m.update_layout(
                height=380,
                yaxis_range=[0, 108],
                xaxis_title="",
                yaxis_title="Score (%)",
                legend_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                yaxis=dict(showgrid=True, gridcolor="#EAE6DF"),
                margin=dict(l=5, r=5, t=35, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#1F2933"),
            )
            st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})

    with m_right:
        if not imp_df.empty:
            st.markdown("**Permutation Feature Importance (Weighted F1 Drop)**")
            fi_df = imp_df.sort_values("Importance Mean", ascending=True)
            fi_colors = ["#B84A27" if v > 0.06 else ("#1E4D3B" if v > 0.02 else "#CBD2D9") for v in fi_df["Importance Mean"]]
            fig_fi = px.bar(
                fi_df,
                x="Importance Mean",
                y="Feature",
                orientation="h",
                error_x="Importance Std",
            )
            fig_fi.update_traces(marker_color=fi_colors)
            fig_fi.update_layout(
                height=380,
                xaxis_title="Mean F1 Decrease",
                yaxis_title="",
                xaxis=dict(showgrid=True, gridcolor="#EAE6DF", zeroline=False),
                margin=dict(l=5, r=15, t=35, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#1F2933"),
            )
            st.plotly_chart(fig_fi, use_container_width=True, config={"displayModeBar": False})

    if not comp_df.empty:
        with st.expander("View Complete Model Evaluation Metrics Table"):
            disp = comp_df.copy()
            for col in ["Train Accuracy", "Test Accuracy", "Balanced Accuracy", "F1-Score (Macro)", "F1-Score (Weighted)", "Top-3 Accuracy", "Top-5 Accuracy"]:
                if col in disp.columns:
                    disp[col] = (disp[col] * 100).round(2).astype(str) + "%"
            st.dataframe(disp[["Model", "Train Accuracy", "Test Accuracy", "Balanced Accuracy", "F1-Score (Macro)", "F1-Score (Weighted)", "Top-3 Accuracy", "Top-5 Accuracy"]], use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 3: DATASET & SCOPE (Concise Overview + Clean Filterable Preview)
# ==============================================================================
with tab_data:
    s_left, s_right = st.columns([1.05, 1.15], gap="large")

    with s_left:
        st.markdown("**Project Summary**")
        st.markdown(
            """
            - **Problem:** Recommend suitable Pakistani meals across 27 dishes from 12 personal and contextual inputs.
            - **Dataset:** `pakistani_meal_choices.csv` (15,000 records, 13 columns, 0 duplicates; missing inputs in `bmi`, `activity_level`, and `budget_pkr`).
            - **Preprocessing:** Stratified 80/20 split performed first to avoid data leakage, followed by median/mode imputation, `StandardScaler`, and `OneHotEncoder` inside one scikit-learn pipeline.
            - **Models Tested:** Dummy Baseline, Decision Tree, Logistic Regression, Random Forest, and **HistGradientBoosting** (selected winner: 47.2% Top-1, 78.6% Top-3, 90.5% Top-5).
            """
        )

    with s_right:
        st.markdown("**Top 10 Most Frequent Dishes in Dataset**")
        top10 = df["recommended_meal"].value_counts().head(10).reset_index()
        top10.columns = ["Meal", "Records"]
        fig_d = px.bar(
            top10.sort_values("Records"),
            x="Records",
            y="Meal",
            orientation="h",
        )
        fig_d.update_traces(marker_color="#1E4D3B")
        fig_d.update_layout(
            height=290,
            xaxis_title="Records",
            yaxis_title="",
            xaxis=dict(showgrid=True, gridcolor="#EAE6DF"),
            margin=dict(l=5, r=15, t=5, b=25),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1F2933"),
        )
        st.plotly_chart(fig_d, use_container_width=True, config={"displayModeBar": False})

    st.divider()
    st.markdown("**Dataset Preview**")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        f_city = st.multiselect("City", sorted(df["city"].dropna().unique().tolist()))
    with fc2:
        f_mt = st.multiselect("Meal Time", sorted(df["meal_time"].dropna().unique().tolist()))
    with fc3:
        f_diet = st.multiselect("Diet", sorted(df["diet_pref"].dropna().unique().tolist()))

    sub_df = df.copy()
    if f_city:
        sub_df = sub_df[sub_df["city"].isin(f_city)]
    if f_mt:
        sub_df = sub_df[sub_df["meal_time"].isin(f_mt)]
    if f_diet:
        sub_df = sub_df[sub_df["diet_pref"].isin(f_diet)]

    st.dataframe(sub_df.head(100), use_container_width=True, height=280, hide_index=True)
    d_left, d_right = st.columns([2.2, 1])
    d_left.markdown(f'<div class="section-note">Showing up to 100 of {len(sub_df):,} matching records (total dataset: {len(df):,}).</div>', unsafe_allow_html=True)
    d_right.download_button(
        "Download Filtered CSV",
        data=sub_df.to_csv(index=False).encode("utf-8"),
        file_name="pakistani_meals_filtered.csv",
        mime="text/csv",
        use_container_width=True,
    )

# Minimalist Footer
st.markdown(
    """
    <div class="footer-line">
        <span>Smart Meal Suggestion System | Machine Learning Project</span>
        <span>Group 11 (Section 5B): Muhammad Aqib (70176769) &amp; Maida Yaqoob (70176684) | University of Lahore</span>
    </div>
    """,
    unsafe_allow_html=True,
)
