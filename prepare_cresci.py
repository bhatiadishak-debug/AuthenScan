import pandas as pd
import os
from src.config import DATA_RAW, DATA_PROCESSED

HUMANS_PATH = os.path.join(DATA_RAW, "cresci-2017.csv", "genuine_accounts.csv", "genuine_users.csv")
BOTS_PATH   = os.path.join(DATA_RAW, "cresci-2017.csv", "social_spambots_1.csv", "spam_user.csv")

KEEP_COLS = [
    "screen_name", "followers_count", "friends_count", "statuses_count",
    "favourites_count", "listed_count", "created_at", "description",
    "url", "verified", "default_profile_image", "default_profile",
]


def load_and_label(path, label):
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    df["label"] = label
    df["text"]  = ""  # no tweet text in this dataset — metadata only
    return df


def main():
    humans = load_and_label(HUMANS_PATH, label=0)
    bots   = load_and_label(BOTS_PATH,   label=1)

    print(f"Humans: {len(humans)} rows")
    print(f"Bots:   {len(bots)} rows")

    combined = pd.concat([humans, bots], ignore_index=True)

    cols = [c for c in KEEP_COLS if c in combined.columns] + ["text", "label"]
    combined = combined[cols]

    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    out = os.path.join(DATA_PROCESSED, "cresci_combined.csv")
    combined.to_csv(out, index=False, encoding="utf-8")
    print(f"\nSaved {len(combined)} rows to cresci_combined.csv")
    print(f"Label distribution:\n{combined['label'].value_counts()}")
    print(f"\nColumns: {list(combined.columns)}")
    print(combined.head(3).to_string())


if __name__ == "__main__":
    main()
