# Smart Meal AI: Pakistani Cuisine Recommendation System

Machine Learning coursework project by **Group 11 (Section 5B)**: Muhammad Aqib (70176769) and Maida Yaqoob (70176684).

## Included Components

- **Streamlit Web Frontend (`app.py`):** 5 interactive pages (Overview, Live Meal Recommender with 1-click presets and strict vegetarian filter, Model Performance & Feature Importance, Dataset Explorer with CSV export, and Project Details).
- **Jupyter Notebook (`notebooks/Smart_Meal_Suggestion_ML.ipynb`):** End-to-end EDA, leak-free preprocessing pipeline, 5-model comparison (Dummy Baseline, Decision Tree, Logistic Regression, Random Forest, HistGradientBoosting), confusion matrix, permutation importance, and Joblib export.
- **Pretrained Model (`models/smart_meal_best_model.joblib`):** Compact 1.74 MB HistGradientBoosting pipeline achieving 47.2% Top-1, 78.6% Top-3, and 90.5% Top-5 test accuracy.
- **Evaluation Reports (`reports/`):** Precomputed CSVs for fast dashboard rendering.
- **Presentation Slides (`Smart_Meal_ML_5Min_Presentation.pptx`):** 6 crisp slides tailored to the 5-minute Machine Learning presentation format.

## Run Locally on Windows (VS Code)

1. Extract this folder and open `Smart_Meal_AI_Final` directly in VS Code.
2. Open **Terminal -> New Terminal** and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

3. Open `http://localhost:8501` in your browser.

## Deploy Free Live Website Link (GitHub + Streamlit Cloud)

1. Create a free account at https://github.com and click **New Repository** (name it `smart-meal-suggestion-ai`, set to **Public**).
2. Upload ALL files and folders inside `Smart_Meal_AI_Final/` to that repository (make sure `app.py` and `requirements.txt` are in the root of the repo).
3. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, choose your repo, set Main file path to `app.py`, and click **Deploy**.
4. Within 2 minutes you will get your permanent live `.streamlit.app` URL!
