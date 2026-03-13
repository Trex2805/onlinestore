import json

import pandas as pd
import streamlit as st

from sentiment_model import analyze_emotion, infer_text_column


st.set_page_config(page_title="Sentiment + Emotion Wheel", layout="wide")
st.title("🛍️ Product Review Sentiment + Emotion Wheel")
st.caption("Upload any CSV/Excel file and analyze review sentiment interactively.")


with st.expander("How it works"):
    st.markdown(
        """
- Supports **any CSV/XLSX** file.
- Automatically tries to detect the review text column.
- Shows **emotion wheel** and sentiment for each review.
- If trained model (`sentiment_model.joblib`) exists, it also shows ML predictions.
        """
    )

uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])

if uploaded:
    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded)
    else:
        df = pd.read_excel(uploaded)

    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    default_col = infer_text_column(df.columns.tolist())
    selected_col = st.selectbox("Select review text column", options=df.columns.tolist(), index=df.columns.tolist().index(default_col))

    if st.button("Analyze Reviews"):
        out = df.copy()
        reports = out[selected_col].astype(str).apply(analyze_emotion)
        out["wheel_sentiment"] = reports.apply(lambda x: x["sentiment"])
        out["dominant_emotion"] = reports.apply(lambda x: x["dominant_emotion"])
        out["emotion_wheel_json"] = reports.apply(lambda x: json.dumps(x["emotion_wheel"]))

        st.success("Emotion analysis completed.")

        dist = out["wheel_sentiment"].value_counts().rename_axis("sentiment").reset_index(name="count")
        st.subheader("Sentiment Distribution")
        st.bar_chart(dist.set_index("sentiment"))

        st.subheader("Analyzed Output")
        st.dataframe(out, use_container_width=True)

        csv_bytes = out.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Results CSV",
            data=csv_bytes,
            file_name="streamlit_predictions.csv",
            mime="text/csv",
        )

st.divider()
st.subheader("Single Review Quick Check")
text = st.text_area("Type a review", "OK this watch is good but feels laggy and expensive")
if st.button("Analyze Single Review"):
    report = analyze_emotion(text)
    col1, col2 = st.columns(2)
    col1.metric("Wheel Sentiment", report["sentiment"])
    col2.metric("Dominant Emotion", report["dominant_emotion"])
    st.json(report["emotion_wheel"])
