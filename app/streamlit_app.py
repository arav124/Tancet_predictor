# Tancet_Prediction.py (robust mapping + top-K display)
import streamlit as st
import pickle, os
import pandas as pd
import numpy as np

st.set_page_config(page_title="TANCET Predictor", layout="centered")

MODEL_PATH = "models/xgb_model.pkl"
COMM_PATH  = "models/le_community.pkl"
COLLE_PATH = "models/le_college.pkl"
MAP_CSV    = "college_mapping.csv"

# --- load model & encoders (stop if missing) ---
def load_or_stop(p):
    if not os.path.exists(p):
        st.error(f"Missing file: {p}")
        st.stop()
    return pickle.load(open(p, "rb"))

model = load_or_stop(MODEL_PATH)
le_comm = load_or_stop(COMM_PATH)
le_college = load_or_stop(COLLE_PATH)

# --- ensure mapping exists, else create placeholder from encoder classes ---
if not os.path.exists(MAP_CSV):
    codes = list(map(str, le_college.classes_))
    df_map = pd.DataFrame({"college_code": codes, "college_name": [f"COLLEGE_{c}" for c in codes]})
    df_map.to_csv(MAP_CSV, index=False)
    st.warning("college_mapping.csv not found — placeholder created. Edit it to add real names.")

# load mapping and normalize
college_map = pd.read_csv(MAP_CSV, dtype=str)
college_map["college_code"] = college_map["college_code"].astype(str).str.strip()
college_map["college_name"] = college_map["college_name"].astype(str).str.strip()
map_dict = dict(zip(college_map["college_code"], college_map["college_name"]))

# --- UI ---
st.title("🎓 TANCET College Predictor")
col1, col2 = st.columns(2)
with col1:
    tancet_mark = st.number_input("TANCET Mark", min_value=0.0, max_value=100.0, value=75.0, step=0.1)
    rank = st.number_input("Rank", min_value=1, max_value=50000, value=1000, step=1)
with col2:
    comm_options = list(le_comm.classes_) if hasattr(le_comm, "classes_") else ["BC","MBC","OC"]
    community = st.selectbox("Community", comm_options)
    year = st.selectbox("Year", [2022, 2023, 2024, 2025])

top_k = st.slider("Top K colleges", 1, 10, 5)

if st.button("Predict"):
    # encode community safely
    try:
        comm_enc = le_comm.transform([community])[0]
    except Exception:
        st.warning("Community not seen by encoder — using fallback.")
        comm_enc = 0

    X = pd.DataFrame([{
        "tancet_mark": float(tancet_mark),
        "rank": float(rank),
        "community_enc": int(comm_enc),
        "year": int(year)
    }])

    # predict probabilities
    probs = model.predict_proba(X)[0]   # shape (n_classes,)
    # get top-k indices
    top_idx = np.argsort(probs)[-top_k:][::-1]
    top_probs = probs[top_idx]

    # convert indices -> college codes using le_college
    try:
        top_codes = list(map(str, le_college.inverse_transform(top_idx)))
    except Exception:
        # fallback if something odd: use string indices
        top_codes = [str(i) for i in top_idx]

    # map to names using dictionary; fallback to code if not found
    top_names = [map_dict.get(code, "Unknown — add to college_mapping.csv") for code in top_codes]

    st.subheader("🏆 Top predictions")
    for i, (code, name, p) in enumerate(zip(top_codes, top_names, top_probs), 1):
        st.markdown(f"**{i}. {name}**  \n• Code: `{code}`  \n• Probability: **{p:.3f}**")

    if st.checkbox("Show full probabilities"):
        all_codes = list(map(str, le_college.inverse_transform(np.arange(model.n_classes_))))
        dfp = pd.DataFrame({"college_code": all_codes, "prob": probs})
        dfp["college_name"] = dfp["college_code"].map(map_dict).fillna("Unknown")
        st.dataframe(dfp.sort_values("prob", ascending=False).reset_index(drop=True))

st.caption("Year affects prediction because the model was trained on year as a feature (cutoffs change across years). If you want predictions only for a specific year, set it and don't change it.")
