import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_MODEL_PATH = "sentiment_model.joblib"
TEXT_COLUMN_CANDIDATES = [
    "review_text",
    "review",
    "comment",
    "comments",
    "feedback",
    "text",
    "description",
]
LABEL_COLUMN_CANDIDATES = ["sentiment", "label", "target", "class", "rating_label"]

EMOTION_ORDER = [
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
]

# Plutchik-inspired 8-emotion wheel lexicon
EMOTION_LEXICON = {
    "joy": {
        "good": 1.0,
        "great": 1.3,
        "excellent": 1.6,
        "amazing": 1.6,
        "happy": 1.4,
        "love": 1.6,
        "loved": 1.6,
        "nice": 1.0,
        "awesome": 1.5,
        "satisfied": 1.4,
        "perfect": 1.5,
        "best": 1.5,
        "worth": 1.0,
    },
    "trust": {
        "reliable": 1.4,
        "consistent": 1.2,
        "stable": 1.2,
        "quality": 1.0,
        "durable": 1.4,
        "safe": 1.3,
        "authentic": 1.3,
        "recommended": 1.2,
        "recommend": 1.2,
        "dependable": 1.4,
        "genuine": 1.2,
    },
    "fear": {
        "scared": 1.4,
        "afraid": 1.4,
        "risky": 1.3,
        "danger": 1.5,
        "unsafe": 1.6,
        "worry": 1.3,
        "worried": 1.3,
        "anxious": 1.4,
    },
    "surprise": {
        "unexpected": 1.3,
        "suddenly": 1.1,
        "wow": 1.2,
        "shocked": 1.5,
        "surprised": 1.3,
        "instantly": 1.0,
    },
    "sadness": {
        "sad": 1.4,
        "disappointed": 1.6,
        "disappointing": 1.6,
        "down": 1.1,
        "regret": 1.5,
        "poor": 1.2,
        "broken": 1.6,
        "laggy": 1.6,
        "slow": 1.2,
        "expensive": 1.3,
        "overpriced": 1.5,
    },
    "disgust": {
        "awful": 1.5,
        "gross": 1.5,
        "waste": 1.4,
        "bad": 1.2,
        "terrible": 1.6,
        "horrible": 1.6,
        "cheap": 1.0,
        "damaged": 1.4,
        "scam": 1.7,
        "fraud": 1.7,
    },
    "anger": {
        "angry": 1.6,
        "frustrated": 1.5,
        "annoyed": 1.5,
        "hate": 1.7,
        "worst": 1.7,
        "useless": 1.5,
        "refund": 1.3,
        "issue": 1.0,
        "problem": 1.1,
        "lag": 1.3,
        "laggy": 1.4,
        "damn": 1.4,
        "shit": 1.7,
        "crap": 1.6,
        "fuck": 1.9,
        "fucking": 1.9,
        "idiot": 1.7,
        "stupid": 1.7,
    },
    "anticipation": {
        "expect": 1.1,
        "expected": 1.1,
        "hope": 1.1,
        "promising": 1.3,
        "soon": 0.9,
        "upcoming": 1.0,
        "future": 0.9,
        "waiting": 1.0,
    },
}

INTENSIFIERS = {"very": 1.3, "too": 1.2, "extremely": 1.5, "really": 1.2, "quite": 1.1}
NEGATIONS = {"not", "never", "no", "hardly", "rarely", "without"}
CONTRAST_WORDS = {"but", "however", "though", "although", "yet"}


def _lazy_import_training_deps():
    import joblib  # type: ignore
    import pandas as pd  # type: ignore
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.metrics import accuracy_score, classification_report  # type: ignore
    from sklearn.model_selection import train_test_split  # type: ignore
    from sklearn.pipeline import Pipeline  # type: ignore

    return {
        "joblib": joblib,
        "pd": pd,
        "TfidfVectorizer": TfidfVectorizer,
        "LogisticRegression": LogisticRegression,
        "accuracy_score": accuracy_score,
        "classification_report": classification_report,
        "train_test_split": train_test_split,
        "Pipeline": Pipeline,
    }


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def _split_clauses(text: str) -> List[str]:
    lowered = text.lower()
    pattern = r"\b(?:" + "|".join(CONTRAST_WORDS) + r")\b"
    parts = [p.strip() for p in re.split(pattern, lowered) if p.strip()]
    return parts if parts else [lowered]


def infer_text_column(columns: List[str]) -> str:
    normalized_map = {c.lower().strip(): c for c in columns}
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in normalized_map:
            return normalized_map[candidate]

    for col in columns:
        name = col.lower()
        if any(k in name for k in ["review", "comment", "feedback", "text"]):
            return col

    return columns[0]


def infer_label_column(columns: List[str]) -> str:
    normalized_map = {c.lower().strip(): c for c in columns}
    for candidate in LABEL_COLUMN_CANDIDATES:
        if candidate in normalized_map:
            return normalized_map[candidate]

    for col in columns:
        name = col.lower()
        if any(k in name for k in ["sentiment", "label", "target", "class"]):
            return col

    return columns[-1]


def emotion_wheel_scores(text: str) -> Dict[str, float]:
    clauses = _split_clauses(text)
    scores = {emotion: 0.0 for emotion in EMOTION_ORDER}

    for clause_index, clause in enumerate(clauses):
        tokens = _tokenize(clause)
        clause_weight = 1.0 + (0.25 * clause_index)

        for i, token in enumerate(tokens):
            prev_token = tokens[i - 1] if i > 0 else ""
            prev2_token = tokens[i - 2] if i > 1 else ""

            intensity = INTENSIFIERS.get(prev_token, 1.0)
            is_negated = prev_token in NEGATIONS or prev2_token in NEGATIONS

            for emotion, words in EMOTION_LEXICON.items():
                if token in words:
                    val = words[token] * intensity * clause_weight
                    if is_negated:
                        opposite_map = {
                            "joy": "sadness",
                            "trust": "disgust",
                            "fear": "trust",
                            "surprise": "anticipation",
                            "sadness": "joy",
                            "disgust": "trust",
                            "anger": "joy",
                            "anticipation": "surprise",
                        }
                        scores[opposite_map[emotion]] += val * 0.8
                    else:
                        scores[emotion] += val

    total = sum(scores.values())
    if total > 0:
        scores = {k: round((v / total) * 100, 2) for k, v in scores.items()}
    return scores


def classify_sentiment_from_emotions(scores: Dict[str, float]) -> str:
    positive = scores["joy"] + scores["trust"] + scores["anticipation"]
    negative = scores["sadness"] + scores["disgust"] + scores["anger"] + scores["fear"]

    if positive == 0 and negative == 0:
        return "neutral"
    if positive >= 20 and negative >= 20:
        return "mixed"
    if abs(positive - negative) <= 8:
        return "mixed"
    return "positive" if positive > negative else "negative"


def analyze_emotion(text: str) -> Dict[str, object]:
    scores = emotion_wheel_scores(text)
    dominant_emotion = max(scores, key=scores.get) if any(scores.values()) else "neutral"
    sentiment = classify_sentiment_from_emotions(scores)
    return {
        "text": text,
        "sentiment": sentiment,
        "dominant_emotion": dominant_emotion,
        "emotion_wheel": scores,
    }


def read_table(path: str):
    deps = _lazy_import_training_deps()
    pd = deps["pd"]
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    if file_path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    raise ValueError("Only CSV or Excel files are supported.")


def load_dataset(data_path: str, text_col: Optional[str], label_col: Optional[str]):
    df = read_table(data_path)
    if df.empty:
        raise ValueError("Dataset is empty.")

    selected_text_col = text_col or infer_text_column(df.columns.tolist())
    selected_label_col = label_col or infer_label_column(df.columns.tolist())

    required_columns = {selected_text_col, selected_label_col}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df[[selected_text_col, selected_label_col]].dropna().copy()
    out[selected_text_col] = out[selected_text_col].astype(str)
    out[selected_label_col] = out[selected_label_col].astype(str)
    return out, selected_text_col, selected_label_col


def train_model(data_path: str, text_col: Optional[str], label_col: Optional[str], model_out: str) -> None:
    deps = _lazy_import_training_deps()
    train_test_split = deps["train_test_split"]
    TfidfVectorizer = deps["TfidfVectorizer"]
    LogisticRegression = deps["LogisticRegression"]
    Pipeline = deps["Pipeline"]
    accuracy_score = deps["accuracy_score"]
    classification_report = deps["classification_report"]
    joblib = deps["joblib"]

    df, selected_text_col, selected_label_col = load_dataset(data_path, text_col, label_col)

    X_train, X_test, y_train, y_test = train_test_split(
        df[selected_text_col],
        df[selected_label_col],
        test_size=0.2,
        random_state=42,
        stratify=df[selected_label_col],
    )

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"Detected text column: {selected_text_col}")
    print(f"Detected label column: {selected_label_col}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, model_out)
    print(f"\nSaved trained model to: {model_out}")


def predict_single(model_path: str, text: str) -> None:
    deps = _lazy_import_training_deps()
    joblib = deps["joblib"]

    model = joblib.load(model_path)
    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    class_probabilities = dict(zip(model.classes_, probabilities))
    emotion_report = analyze_emotion(text)

    print(f"Review: {text}")
    print(f"ML predicted sentiment: {prediction}")
    print(f"ML confidence by class: {class_probabilities}")
    print(f"Emotion-wheel sentiment: {emotion_report['sentiment']}")
    print(f"Dominant emotion: {emotion_report['dominant_emotion']}")
    print(f"Emotion wheel (%): {emotion_report['emotion_wheel']}")


def predict_file(model_path: str, input_path: str, text_col: Optional[str], output_path: str) -> None:
    deps = _lazy_import_training_deps()
    joblib = deps["joblib"]

    model = joblib.load(model_path)
    df = read_table(input_path)
    if df.empty:
        raise ValueError("Input file is empty.")

    selected_text_col = text_col or infer_text_column(df.columns.tolist())
    if selected_text_col not in df.columns:
        raise ValueError(f"Column '{selected_text_col}' not found in prediction file")

    df["predicted_sentiment"] = model.predict(df[selected_text_col].astype(str))
    emotion_reports = df[selected_text_col].astype(str).apply(analyze_emotion)
    df["wheel_sentiment"] = emotion_reports.apply(lambda x: x["sentiment"])
    df["dominant_emotion"] = emotion_reports.apply(lambda x: x["dominant_emotion"])
    df["emotion_wheel_json"] = emotion_reports.apply(lambda x: json.dumps(x["emotion_wheel"]))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Detected text column: {selected_text_col}")
    print(f"Predictions saved to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and use a product-review sentiment model with emotion wheel analysis."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a sentiment model")
    train_parser.add_argument("--data", required=True, help="Path to CSV/Excel dataset")
    train_parser.add_argument("--text-col", default=None, help="Optional review text column")
    train_parser.add_argument("--label-col", default=None, help="Optional label column")
    train_parser.add_argument("--model-out", default=DEFAULT_MODEL_PATH, help="Output model file")

    predict_parser = subparsers.add_parser("predict", help="Predict sentiment with trained model")
    predict_parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to trained model")
    predict_group = predict_parser.add_mutually_exclusive_group(required=True)
    predict_group.add_argument("--text", help="Single review text")
    predict_group.add_argument("--input-file", help="CSV/Excel file with reviews")
    predict_parser.add_argument("--text-col", default=None, help="Optional review text column")
    predict_parser.add_argument("--output-file", default="predictions.csv", help="Output CSV")

    wheel_parser = subparsers.add_parser("wheel", help="Run emotion-wheel analysis")
    wheel_group = wheel_parser.add_mutually_exclusive_group(required=True)
    wheel_group.add_argument("--text", help="Single review text")
    wheel_group.add_argument("--input-file", help="CSV file with reviews")
    wheel_parser.add_argument("--text-col", default=None, help="Optional review text column")
    wheel_parser.add_argument("--output-file", default="wheel_analysis.csv", help="Output CSV")

    return parser.parse_args()


def run_wheel_file(input_path: str, text_col: Optional[str], output_path: str) -> None:
    import csv

    in_path = Path(input_path)
    if in_path.suffix.lower() != ".csv":
        raise ValueError("wheel --input-file currently supports CSV files only.")

    with in_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError("Input CSV is empty")

    selected_text_col = text_col or infer_text_column(list(rows[0].keys()))
    if selected_text_col not in rows[0]:
        raise ValueError(f"Column '{selected_text_col}' not found in CSV input")

    for row in rows:
        report = analyze_emotion(str(row[selected_text_col]))
        row["wheel_sentiment"] = report["sentiment"]
        row["dominant_emotion"] = report["dominant_emotion"]
        row["emotion_wheel_json"] = json.dumps(report["emotion_wheel"])

    fieldnames = list(rows[0].keys())
    with Path(output_path).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Detected text column: {selected_text_col}")
    print(f"Wheel analysis saved to: {output_path}")


def main() -> None:
    args = parse_args()

    if args.command == "train":
        train_model(args.data, args.text_col, args.label_col, args.model_out)
    elif args.command == "predict":
        if args.text:
            predict_single(args.model, args.text)
        else:
            predict_file(args.model, args.input_file, args.text_col, args.output_file)
    elif args.command == "wheel":
        if args.text:
            print(json.dumps(analyze_emotion(args.text), indent=2))
        else:
            run_wheel_file(args.input_file, args.text_col, args.output_file)


if __name__ == "__main__":
    main()
