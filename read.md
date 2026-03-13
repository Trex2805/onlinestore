# Product Review Sentiment + Emotion Wheel (Execution Guide)

This project supports:
1. **ML sentiment model** (TF-IDF + Logistic Regression)
2. **Emotion wheel analysis** for complex comments (Plutchik-inspired 8 emotions)
3. **Streamlit app** for interactive upload + prediction

## Plutchik Emotion Wheel (Theory)
Plutchik's theory of emotion was proposed by the American psychologist **Robert Plutchik**.
He defines 8 basic emotions:

- Joy ↔ Sadness
- Trust ↔ Disgust
- Fear ↔ Anger
- Surprise ↔ Anticipation

These emotions can combine to form more complex feelings (example: **Joy + Trust = Love**),
and each emotion can vary in intensity (example: **Annoyance → Anger → Rage**).

---

## New improvements added
- Better review vocabulary (including words like **expensive, overpriced, scam, fraud** and common slang/cuss words such as **damn, crap, shit, fuck**).
- Better handling of mixed comments like:
  `OK this watch is good but this feels laggy and expensive`
- Plug-and-play CSV/XLSX support:
  - no strict column naming required
  - text column can be auto-detected
  - label column can be auto-detected for training

---

## 1) Install dependencies

```bash
pip install pandas scikit-learn joblib openpyxl streamlit
```

> No paid API key is required. Everything runs locally with free libraries.

---

## 2) Train model (auto-detect columns)

```bash
python sentiment_model.py train --data your_dataset.csv --model-out sentiment_model.joblib
```

If needed, you can still pass explicit columns:

```bash
python sentiment_model.py train --data your_dataset.csv --text-col review_text --label-col sentiment --model-out sentiment_model.joblib
```

---

## 3) Predict one review (ML + emotion wheel)

```bash
python sentiment_model.py predict --model sentiment_model.joblib --text "OK this watch is good but this feels laggy and expensive"
```

---

## 4) Batch prediction (plug-and-play file upload style)

```bash
python sentiment_model.py predict --model sentiment_model.joblib --input-file any_reviews_file.csv --output-file predictions.csv
```

Output adds:
- `predicted_sentiment`
- `wheel_sentiment`
- `dominant_emotion`
- `emotion_wheel_json`

---

## 5) Emotion wheel only (no ML required)

### Single text
```bash
python sentiment_model.py wheel --text "This phone is good but battery is shit"
```

### CSV file
```bash
python sentiment_model.py wheel --input-file any_reviews_file.csv --output-file wheel_analysis.csv
```

---

## 6) Run Streamlit app (interactive UI)

```bash
streamlit run streamlit_app.py
```

Then open the local URL shown by Streamlit (usually `http://localhost:8501`).

In the app, you can:
- upload CSV/XLSX
- choose or auto-detect review text column
- run emotion analysis
- download output CSV
- quickly test single review text
