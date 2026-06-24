import pandas as pd
import os
from src.config import DATA_PROCESSED
from src.data_loader import load_raw_data
from src.features import extract_metadata_features, extract_text_features, combine_features
from src.model import train, evaluate, save_model


def run_training(data_file: str = "cresci_combined.csv", from_processed: bool = True):
    if from_processed:
        path = os.path.join(DATA_PROCESSED, data_file)
        df = pd.read_csv(path)
        print(f"Loaded {len(df)} rows from processed/{data_file}")
    else:
        df = load_raw_data(data_file)

    text_col  = "Tweet"    if "Tweet"     in df.columns else "text"
    label_col = "Bot Label" if "Bot Label" in df.columns else "label"

    print(f"\nLabel distribution:\n{df[label_col].value_counts()}")

    meta  = extract_metadata_features(df)
    tfidf, vectorizer = extract_text_features(df[text_col] if text_col in df.columns else pd.Series([""] * len(df)))
    X = combine_features(meta, tfidf)
    y = df[label_col].values

    model, X_test, y_test = train(X, y, model_type="xgb")
    evaluate(model, X_test, y_test)
    save_model(model, vectorizer)


if __name__ == "__main__":
    run_training()
