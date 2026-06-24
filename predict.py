import pandas as pd
from src.features import extract_metadata_features, extract_text_features, combine_features
from src.model import load_model


def predict_profile(profile: dict) -> dict:
    model, vectorizer = load_model()
    df   = pd.DataFrame([profile])
    meta = extract_metadata_features(df)
    text = df["text"] if "text" in df.columns else pd.Series([""])
    tfidf, _ = extract_text_features(text, vectorizer=vectorizer, fit=False)
    X = combine_features(meta, tfidf)

    prediction = model.predict(X)[0]
    confidence = max(model.predict_proba(X)[0]) * 100
    label = "Bot" if prediction == 1 else "Human"
    return {"label": label, "confidence": round(confidence, 1)}


if __name__ == "__main__":
    # Cresci-2017 social spambots: low tweet count, high friends, very low favourites
    # Humans: high tweet count, balanced ratio, lots of favourites
    profiles = [
        {
            "name": "Social Spambot (Cresci pattern)",
            "screen_name": "followback2024",
            "followers_count": 1200,
            "friends_count": 3500,
            "statuses_count": 300,       # bots rarely tweet
            "favourites_count": 10,      # bots almost never like posts
            "listed_count": 0,
            "created_at": "Mon Jan 10 08:00:00 +0000 2013",
            "description": "Follow me I follow back",
            "url": None,
            "verified": False,
            "default_profile_image": 0,
            "text": "",
        },
        {
            "name": "Normal Human",
            "screen_name": "dishab_dev",
            "followers_count": 420,
            "friends_count": 310,
            "statuses_count": 14500,     # humans tweet a lot over the years
            "favourites_count": 8200,    # humans like posts regularly
            "listed_count": 12,
            "created_at": "Fri Mar 15 14:22:00 +0000 2014",
            "description": "Developer | Coffee addict | Building cool things",
            "url": "https://myportfolio.dev",
            "verified": False,
            "default_profile_image": 0,
            "text": "",
        },
        {
            "name": "Borderline — follows many, rarely engages",
            "screen_name": "trendy_updates",
            "followers_count": 800,
            "friends_count": 2100,
            "statuses_count": 600,       # low tweets relative to account age
            "favourites_count": 90,      # barely likes anything
            "listed_count": 1,
            "created_at": "Tue Sep 05 09:10:00 +0000 2015",
            "description": "Trending topics and news",
            "url": None,
            "verified": False,
            "default_profile_image": 0,
            "text": "",
        },
    ]

    print("=" * 55)
    print("  AuthenScan — Live Profile Tests")
    print("=" * 55)
    for p in profiles:
        result = predict_profile(p)
        bar = "BOT  " if result["label"] == "Bot" else "HUMAN"
        print(f"\n[{bar}] {p['name']}")
        print(f"       screen_name      : @{p['screen_name']}")
        print(f"       followers/friends: {p['followers_count']} / {p['friends_count']}")
        print(f"       total tweets     : {p['statuses_count']}")
        print(f"       has bio          : {'yes' if p['description'] else 'no'}")
        print(f"  --> Prediction: {result['label']} ({result['confidence']}% confidence)")
    print("\n" + "=" * 55)
