# CineRank Project Walkthrough

This file explains how the whole CineRank project works, from the dataset and
model training pipeline to the FastAPI backend and animated frontend.

## 1. Project Goal

CineRank predicts an IMDb-style movie rating from movie details:

- Genre
- Director
- Lead actor
- Release year
- Duration
- Audience votes

It is a regression project, not a classification project. That means the model
predicts a number like `7.4`, not a class like `Hit` or `Flop`.

## 2. Project Structure

```text
MovieML/
├── app.py                         # FastAPI backend and API routes
├── train.py                       # Model training and artifact generation
├── start_server.bat               # Windows launcher for the local server
├── requirements.txt               # Python dependencies
├── README.md                      # Short project overview
├── WALKTHROUGH.md                 # Full project explanation
├── model.pkl                      # Trained model artifact
├── encoders.pkl                   # Saved encoding/statistics artifact
├── metrics.json                   # Saved evaluation metrics
├── dataset/
│   └── IMDb Movies India.csv      # Source movie dataset
└── static/
    ├── landing.html               # Animated 3D landing page
    ├── landing.css                # Landing page styling and animation
    ├── landing.js                 # Landing page 3D pointer motion and redirect
    ├── index.html                 # Main prediction app UI
    ├── style.css                  # Main app styling
    └── app.js                     # Main app browser logic
```

## 3. How To Run The Project

Open a terminal in the project folder:

```powershell
cd "C:\Users\Other\OneDrive\Desktop\MovieML"
.\start_server.bat
```

Then open:

```text
http://127.0.0.1:8001
```

The landing page opens first. Clicking `Enter Main Application` sends you to:

```text
http://127.0.0.1:8001/app
```

You can also start the server manually:

```powershell
py -m uvicorn app:app --host 127.0.0.1 --port 8001
```

## 4. Frontend Flow

The frontend has two main screens.

### Landing Page

Files:

- `static/landing.html`
- `static/landing.css`
- `static/landing.js`

The landing page is movie-themed and animated. It contains:

- A 3D-style projector
- Animated reels
- Projector beam
- Film ribbons
- Tickets
- Clapperboard animation
- Mouse/pointer-based 3D tilt

When the user clicks the button, `landing.js` redirects to:

```javascript
window.location.href = '/app'
```

### Main Prediction App

Files:

- `static/index.html`
- `static/style.css`
- `static/app.js`

The main app lets the user enter movie details and click `Predict Rating`.
The browser sends a POST request to the backend endpoint:

```text
POST /predict
```

It also supports:

- `Random` button: calls `GET /random`
- Metrics dashboard: calls `GET /metrics`

## 5. Backend Flow

The backend is in `app.py`.

Main routes:

```text
GET  /          -> serves static/landing.html
GET  /app       -> serves static/index.html
POST /predict   -> predicts a movie rating
GET  /metrics   -> returns model metrics
GET  /random    -> returns a random movie profile from the dataset
```

On startup, the app loads:

- `model.pkl`
- `encoders.pkl`
- `metrics.json`
- random movie profiles from `dataset/IMDb Movies India.csv`

The app uses FastAPI lifespan startup logic so the artifacts are ready before
the API handles requests.

## 6. Prediction Flow

When the user clicks `Predict Rating`:

1. `static/app.js` collects form values.
2. It sends JSON to `POST /predict`.
3. `app.py` validates the input using the `PredictRequest` Pydantic model.
4. The backend recreates the same engineered features used during training.
5. The trained model predicts a rating.
6. The rating is clipped between `1.0` and `10.0`.
7. The backend returns:

```json
{
  "rating": 8.3,
  "confidence_low": 7.5,
  "confidence_high": 9.1,
  "feature_influences": [
    {"name": "Votes", "value": 100},
    {"name": "Year", "value": 93},
    {"name": "Director", "value": 63}
  ]
}
```

8. The frontend renders the rating, stars, verdict badge, confidence range, and
   top feature influences.

## 7. Dataset

The dataset is:

```text
dataset/IMDb Movies India.csv
```

Important columns:

- `Name`
- `Year`
- `Duration`
- `Genre`
- `Rating`
- `Votes`
- `Director`
- `Actor 1`
- `Actor 2`
- `Actor 3`

Only rows with an existing `Rating` value can be used for supervised training.
The current dataset has more total rows than trainable rows because some movies
do not have ratings.

## 8. Training Pipeline

The training script is:

```text
train.py
```

Run it with:

```powershell
py train.py
```

The training pipeline does these steps:

1. Loads the CSV dataset.
2. Cleans the data.
3. Extracts numeric year from values like `(2019)`.
4. Extracts numeric duration from values like `109 min`.
5. Cleans vote counts by removing commas and non-numeric characters.
6. Drops rows where `Rating` is missing.
7. Fills missing categorical values with `Unknown`.
8. Builds engineered features.
9. Evaluates the model using an 80/20 train/test split.
10. Trains the final saved model on all cleaned rated rows.
11. Saves the model artifacts.

Generated files:

```text
model.pkl
encoders.pkl
metrics.json
```

After retraining, restart the server so `app.py` loads the new artifacts.

## 9. Feature Engineering

The model does not use raw text directly. It converts movie details into numeric
features.

Important features include:

- Bayesian target encoding for director
- Bayesian target encoding for actor
- Bayesian target encoding for genre
- Average vote popularity by director
- Average vote popularity by actor
- Average vote popularity by genre
- Director movie count
- Actor movie count
- Director rating consistency
- Actor rating consistency
- Year
- Decade
- Duration
- Log duration
- Log votes
- Square-root votes
- High-vote flag

These features are created in `train.py` and recreated during prediction in
`app.py`. The feature names must stay synchronized between both files.

## 10. Model

The model is:

```text
HistGradientBoostingRegressor
```

This is a scikit-learn regression model designed for tabular data. It predicts a
continuous rating value.

The saved model file is:

```text
model.pkl
```

The saved encoder/statistics file is:

```text
encoders.pkl
```

`encoders.pkl` contains target encoding maps, fallback averages, feature names,
and feature importance data.

## 11. Current Metrics

The current `metrics.json` reports:

```json
{
  "rmse": 0.9933,
  "mae": 0.7534,
  "r2": 0.4693,
  "within_1": 0.7235,
  "within_05": 0.4432
}
```

Meaning:

- `MAE`: average prediction error is about `0.75` rating points.
- `RMSE`: larger errors are about `0.99` rating points on average.
- `R2`: the model explains about `46.9%` of rating variance.
- `within_1`: about `72.35%` of predictions are within 1 rating point.
- `within_05`: about `44.32%` of predictions are within 0.5 rating points.

Because this is regression, `within_1` is the closest thing to an accuracy-style
metric.

## 12. Random Movie Button

The Random button calls:

```text
GET /random
```

Earlier, the project used a hardcoded list of a few famous movies. Now it loads
random profiles from the dataset. The backend builds a usable movie pool on
startup and chooses from thousands of profiles.

The random endpoint returns data like:

```json
{
  "name": "Singham",
  "genre": "Action",
  "director": "Rohit Shetty",
  "actor": "Ajay Devgn",
  "year": 2011,
  "duration": 143,
  "votes": 17000
}
```

The frontend fills the form with this data and automatically predicts.

## 13. Common Problems

### Port already in use

Error:

```text
WinError 10048: only one usage of each socket address is normally permitted
```

Cause:

Another server is already running on port `8001`.

Fix:

Use the updated launcher:

```powershell
.\start_server.bat
```

The script automatically stops an existing process on port `8001` before
starting the app.

### Model files missing

Error:

```text
model.pkl not found
```

Fix:

Run:

```powershell
py train.py
```

Then restart the server.

### App does not show latest changes

Restart the server:

```powershell
.\start_server.bat
```

Then refresh the browser. For CSS/JS changes, use a hard refresh if needed.

## 14. Development Notes

When changing the model features:

- Update `train.py` feature generation.
- Update `app.py` prediction feature generation.
- Retrain with `py train.py`.
- Restart the server.

When changing frontend UI:

- Landing page changes go in `static/landing.html`, `static/landing.css`, and
  `static/landing.js`.
- Main app changes go in `static/index.html`, `static/style.css`, and
  `static/app.js`.

When changing routes:

- Update `app.py`.
- Restart the server.

## 15. End-To-End Summary

The full project flow is:

```text
IMDb CSV dataset
      |
      v
train.py cleans data and engineers features
      |
      v
HistGradientBoostingRegressor is trained
      |
      v
model.pkl, encoders.pkl, metrics.json are saved
      |
      v
app.py loads artifacts on startup
      |
      v
landing page opens at /
      |
      v
main app opens at /app
      |
      v
frontend sends movie details to /predict
      |
      v
backend returns predicted rating
      |
      v
frontend displays rating, confidence range, and influences
```

