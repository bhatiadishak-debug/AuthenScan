import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp

nltk.download("stopwords", quiet=True)


def _col(df, *names, default=0):
    """Return the first matching column name found in df, else a default Series."""
    for name in names:
        if name in df.columns:
            return df[name]
    return pd.Series([default] * len(df), index=df.index)


def extract_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=df.index)

    followers = _col(df, "Follower Count", "followers_count").fillna(0)
    friends   = _col(df, "friends_count").fillna(0)
    statuses  = _col(df, "statuses_count").fillna(0)
    retweets  = _col(df, "Retweet Count").fillna(0)
    mentions  = _col(df, "Mention Count").fillna(0)

    features["followers_count"]  = followers
    features["friends_count"]    = friends
    features["statuses_count"]   = statuses
    features["retweet_count"]    = retweets
    features["mention_count"]    = mentions
    features["favourites_count"] = _col(df, "favourites_count").fillna(0)

    # follower/following ratio — bots follow many, have few followers
    features["follow_ratio"] = followers / (friends + 1)

    # account age in days
    created_col = _col(df, "Created At", "created_at", default=None)
    if created_col is not None and not isinstance(created_col, int):
        created = pd.to_datetime(created_col, errors="coerce", utc=True)
        now = pd.Timestamp.now(tz="UTC")
        features["account_age_days"] = (now - created).dt.days.fillna(0)
    else:
        features["account_age_days"] = 0

    features["tweets_per_day"] = statuses / (features["account_age_days"] + 1)

    # profile completeness
    features["has_description"] = _col(df, "description").notna().astype(int)
    features["has_location"]    = _col(df, "Location", "location").replace("", pd.NA).notna().astype(int)
    features["has_hashtags"]    = _col(df, "Hashtags").notna().astype(int)
    features["has_url"]         = _col(df, "url").notna().astype(int)

    verified_raw = _col(df, "Verified", "verified")
    features["verified"] = verified_raw.map(lambda v: 1 if v in (True, 1, "True", "true") else 0)

    # username digit pattern — bots often have random digit suffixes
    username_col = _col(df, "Username", "screen_name", default="")
    features["username_has_digits"] = (
        username_col.astype(str).str.contains(r"\d{4,}", regex=True).astype(int)
    )

    features["default_profile_image"] = _col(df, "default_profile_image").fillna(0).astype(int)

    return features.fillna(0)


def extract_text_features(texts: pd.Series, vectorizer=None, fit=True):
    import scipy.sparse as sp_local

    texts = texts.fillna("").astype(str)

    # if all text is empty skip TF-IDF entirely
    if texts.str.strip().eq("").all():
        empty = sp_local.csr_matrix((len(texts), 0))
        return empty, None

    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))

    if fit:
        tfidf_matrix = vectorizer.fit_transform(texts)
    else:
        if vectorizer is None:
            return sp_local.csr_matrix((len(texts), 0)), None
        tfidf_matrix = vectorizer.transform(texts)

    return tfidf_matrix, vectorizer


def combine_features(meta_df: pd.DataFrame, tfidf_matrix):
    meta_sparse = sp.csr_matrix(meta_df.values.astype(float))
    return sp.hstack([meta_sparse, tfidf_matrix])
