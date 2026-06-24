# AuthenScan

ML-powered bot and fake account detector. Trained on the Cresci-2017 Twitter dataset using XGBoost with metadata + TF-IDF text features.

## Features

- **89%+ F1 score** on the Cresci-2017 social spambot benchmark
- Metadata signals: follow ratio, account age, tweet velocity, profile completeness
- Text signals: TF-IDF n-gram analysis of bio and tweet content
- REST API (Flask) + React/TypeScript frontend
- Single-profile CLI for quick testing

## Project Structure

```
authenscan/
├── app.py              # Flask REST API
├── train.py            # Model training pipeline
├── predict.py          # CLI prediction tool
├── prepare_cresci.py   # Data preparation from Cresci-2017 raw CSVs
├── generate_data.py    # Synthetic data generator (dev/testing)
├── src/
│   ├── features.py     # Metadata + TF-IDF feature extraction
│   ├── model.py        # XGBoost training, evaluation, persistence
│   ├── data_loader.py  # Data loading utilities
│   └── config.py       # Paths and hyperparameters
├── frontend/           # React + TypeScript UI (Vite)
├── models/             # Trained model (authenscan_model.pkl)
├── data/processed/     # Cresci-2017 combined CSV
└── outputs/            # Confusion matrix and evaluation plots
```

## Quick Start

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the API

```bash
python app.py
```

The API starts at `http://localhost:5000`.

### 3. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/predict` to the Flask API automatically.

### 4. CLI prediction

```bash
python predict.py
```

### 5. Retrain the model

Place the Cresci-2017 CSVs under `data/raw/cresci-2017.csv/` then:

```bash
python prepare_cresci.py
python train.py
```

## API

**POST /predict**

```json
{
  "screen_name": "followback2024",
  "followers_count": 1200,
  "friends_count": 3500,
  "statuses_count": 300,
  "favourites_count": 10,
  "description": "Follow me I follow back"
}
```

Response:

```json
{
  "prediction": "bot",
  "confidence": 94.7,
  "scores": { "human": 5.3, "bot": 94.7 }
}
```

**GET /health** — liveness check  
**GET /** — API info

## Dataset

[Cresci-2017](https://botometer.osome.iu.edu/bot-repository/datasets.html) — a benchmark Twitter bot detection dataset with genuine accounts and three categories of social spambots.

## Tech Stack

- **ML**: scikit-learn, XGBoost, NLTK
- **API**: Flask, flask-cors
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS
- **Data**: pandas, numpy
