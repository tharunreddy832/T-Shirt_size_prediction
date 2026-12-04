"""T-Shirt Size Predictor using K Nearest Neighbour (KNN).
Author: M Venkat Naik | Bytexl | LinkedIn
Run:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

MAROON, BLACK, GREY = "#7B1E2B", "#141414", "#999999"
COLORS = {"S": GREY, "M": MAROON, "L": BLACK}
LABELS = ["S", "M", "L"]

st.set_page_config(page_title="T-Shirt Size Predictor (KNN)", page_icon="👕", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).parent / "tshirt_data.csv")


def build_model(X, y, k: int) -> KNeighborsClassifier:
    return KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X, y)


df = load_data()
X, y = df[["Height", "Weight"]], df["Size"]

# ---------- Sidebar: user inputs ----------
st.sidebar.header("Customer details")
height = st.sidebar.slider("Height (cm)", 140, 190, 161)
weight = st.sidebar.slider("Weight (kg)", 40, 90, 61)
k = st.sidebar.slider("K (number of neighbours)", 1, 9, 3, step=2,
                      help="Odd values avoid ties in the vote.")
st.sidebar.caption("M Venkat Naik | Bytexl | LinkedIn")

# ---------- Header ----------
st.markdown(f"<h1 style='color:{MAROON};margin-bottom:0'>👕 T-Shirt Size Predictor</h1>",
            unsafe_allow_html=True)
st.write("Predicts size **S / M / L** from height and weight using the "
         "**K Nearest Neighbour** algorithm.")

# ---------- Predict ----------
model = build_model(X, y, k)
new = pd.DataFrame([[height, weight]], columns=["Height", "Weight"])
pred = model.predict(new)[0]
dist, idx = model.kneighbors(new)
neighbours = df.iloc[idx[0]].copy()
neighbours["Distance"] = dist[0].round(2)
neighbours.insert(0, "Rank", range(1, len(neighbours) + 1))
votes = neighbours["Size"].value_counts()

tab1, tab2, tab3 = st.tabs(["Prediction", "Model metrics", "Dataset"])

with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(
            f"<div style='background:{MAROON};color:white;padding:24px;border-radius:12px;"
            f"text-align:center'><div style='font-size:18px'>Recommended size</div>"
            f"<div style='font-size:72px;font-weight:700'>{pred}</div></div>",
            unsafe_allow_html=True)
        st.write("")
        st.write("**Votes from the nearest neighbours**")
        st.dataframe(votes.rename("Votes").to_frame(), width='stretch')
        st.write(f"**{k} nearest neighbours**")
        st.dataframe(neighbours.set_index("Rank"), width='stretch')
    with c2:
        fig, ax = plt.subplots(figsize=(7, 5))
        for size, g in df.groupby("Size"):
            ax.scatter(g["Height"], g["Weight"], c=COLORS[size], label=size, s=60)
        ax.scatter(neighbours["Height"], neighbours["Weight"], s=260,
                   facecolors="none", edgecolors=MAROON, linewidths=2, label="Neighbours")
        ax.scatter(height, weight, marker="*", s=400, c="gold",
                   edgecolors=BLACK, label="New customer", zorder=5)
        ax.set_xlabel("Height (cm)")
        ax.set_ylabel("Weight (kg)")
        ax.set_title(f"KNN with K = {k}")
        ax.legend()
        st.pyplot(fig)

with tab2:
    st.write("Model evaluated on a held-out test set (25% of the data).")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=3, stratify=y)
    eval_model = build_model(X_tr, y_tr, k)
    y_pred = eval_model.predict(X_te)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy_score(y_te, y_pred):.3f}")
    m2.metric("Precision", f"{precision_score(y_te, y_pred, average='macro', zero_division=0):.3f}")
    m3.metric("Recall", f"{recall_score(y_te, y_pred, average='macro', zero_division=0):.3f}")
    m4.metric("F1-score", f"{f1_score(y_te, y_pred, average='macro', zero_division=0):.3f}")
    cm = pd.DataFrame(confusion_matrix(y_te, y_pred, labels=LABELS),
                      index=[f"Actual {s}" for s in LABELS],
                      columns=[f"Predicted {s}" for s in LABELS])
    st.write("**Confusion matrix**")
    st.dataframe(cm, width='stretch')
    st.write("**Classification report**")
    rep = classification_report(y_te, y_pred, labels=LABELS, zero_division=0, output_dict=True)
    st.dataframe(pd.DataFrame(rep).T.round(2), width='stretch')
    st.caption("The test set is small (6 rows), so scores are only indicative.")

with tab3:
    st.write(f"{len(df)} sample records")
    st.dataframe(df, width='stretch')
    st.download_button("Download CSV", df.to_csv(index=False), "tshirt_data.csv", "text/csv")
