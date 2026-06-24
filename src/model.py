import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE, TEST_SIZE


def get_model(model_type: str = "xgb", scale_pos_weight: float = 1.0):
    if model_type == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced")
    return XGBClassifier(
        n_estimators=200, random_state=RANDOM_STATE, eval_metric="logloss",
        verbosity=0, scale_pos_weight=scale_pos_weight
    )


def train(X, y, model_type: str = "xgb"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    # handle class imbalance: weight bots higher since they're the minority
    n_human = (y_train == 0).sum()
    n_bot   = (y_train == 1).sum()
    scale   = n_human / n_bot if n_bot > 0 else 1.0
    print(f"Class balance — humans: {n_human}, bots: {n_bot}, scale_pos_weight: {scale:.2f}")
    model = get_model(model_type, scale_pos_weight=scale)
    print(f"Training {model_type.upper()} model...")
    model.fit(X_train, y_train)
    return model, X_test, y_test


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Human", "Bot"]))
    _plot_confusion_matrix(y_test, y_pred)
    return acc


def _plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Human", "Bot"], yticklabels=["Human", "Bot"])
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("AuthenScan — Confusion Matrix")
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(path)
    print(f"Confusion matrix saved to {path}")


def save_model(model, vectorizer, filename: str = "authenscan_model.pkl"):
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump({"model": model, "vectorizer": vectorizer}, path)
    print(f"Model saved to {path}")


def load_model(filename: str = "authenscan_model.pkl"):
    path = os.path.join(MODELS_DIR, filename)
    bundle = joblib.load(path)
    return bundle["model"], bundle["vectorizer"]
