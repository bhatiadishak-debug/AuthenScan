import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta
from src.config import DATA_RAW

random.seed(42)
np.random.seed(42)

HUMAN_TWEETS = [
    "Just had the best coffee this morning, feeling ready for the day!",
    "Watched an amazing documentary last night about ocean life.",
    "Can't believe how fast time flies. My niece is already 5 years old.",
    "Working on a new side project, really excited about it.",
    "The weather today is absolutely beautiful, went for a long walk.",
    "Finally finished reading that book everyone was talking about. 10/10.",
    "Cooking dinner for the first time in weeks, wish me luck lol",
    "Had a great meeting today, the team is really coming together.",
    "Random thought: why do we park in driveways and drive on parkways?",
    "Listening to this album on repeat, it's so good.",
    "My cat knocked over my entire setup today. Chaos.",
    "Trying to learn guitar. Day 3. My fingers hurt.",
    "Started journaling again. It actually helps more than I expected.",
    "The sunset today was unreal. Should have taken a photo.",
    "Just discovered this tiny cafe near my office. Hidden gem.",
]

BOT_TWEETS = [
    "Buy followers now! Click here http://spam.link FREE",
    "GET RICH QUICK 10000 followers overnight http://spam.link",
    "Free gift cards click now limited offer http://spam.link",
    "Follow for follow! Gain 10000 real followers fast http://spam.link",
    "Make money online from home http://spam.link click now",
    "Buy cheap followers views likes http://spam.link",
    "Work from home earn $500 daily http://spam.link",
    "Click here free iPhone giveaway http://spam.link",
    "Increase your followers instantly http://spam.link FREE",
    "Hot singles in your area click http://spam.link",
    "FREE followers FREE likes FREE views http://spam.link",
    "Crypto investment 1000% returns guaranteed http://spam.link",
    "Download free movies click http://spam.link",
    "Earn money online click here http://spam.link now",
    "Get verified badge now http://spam.link cheap fast",
]


def random_date(start_year: int, end_year: int) -> str:
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = end - start
    return (start + timedelta(days=random.randint(0, delta.days))).strftime("%Y-%m-%d %H:%M:%S+00:00")


def generate_human(n: int) -> list:
    records = []
    for i in range(n):
        followers = random.randint(50, 5000)
        friends = random.randint(30, 3000)
        age_days = random.randint(365, 3000)
        records.append({
            "screen_name": f"{''.join(random.choices('abcdefghijklmnopqrstuvwxyz', k=random.randint(5,10)))}",
            "followers_count": followers,
            "friends_count": friends,
            "statuses_count": random.randint(100, 8000),
            "favourites_count": random.randint(200, 20000),
            "listed_count": random.randint(0, 50),
            "created_at": random_date(2010, 2022),
            "description": random.choice([
                "Just a person who loves life.",
                "Developer | Coffee addict | Dog lover",
                "Photographer and traveler.",
                "Student at a university.",
                "Working in tech, writing on the side.",
            ]),
            "url": random.choice([None, "https://myblog.com", None, None]),
            "verified": random.choice([0, 0, 0, 1]),
            "default_profile_image": 0,
            "text": random.choice(HUMAN_TWEETS),
            "label": 0,
        })
    return records


def generate_bot(n: int) -> list:
    records = []
    for i in range(n):
        records.append({
            "screen_name": f"user{''.join(str(random.randint(0,9)) for _ in range(8))}",
            "followers_count": random.randint(0, 50),
            "friends_count": random.randint(500, 5000),
            "statuses_count": random.randint(10000, 100000),
            "favourites_count": random.randint(0, 10),
            "listed_count": 0,
            "created_at": random_date(2020, 2024),
            "description": random.choice(["", "", "Follow me!", ""]),
            "url": None,
            "verified": 0,
            "default_profile_image": random.choice([1, 1, 0]),
            "text": random.choice(BOT_TWEETS),
            "label": 1,
        })
    return records


def main():
    humans = generate_human(1000)
    bots = generate_bot(1000)
    df = pd.DataFrame(humans + bots).sample(frac=1, random_state=42).reset_index(drop=True)
    path = os.path.join(DATA_RAW, "users.csv")
    df.to_csv(path, index=False)
    print(f"Dataset saved: {len(df)} rows ({df['label'].sum()} bots, {(df['label']==0).sum()} humans)")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
