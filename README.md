# 🎬 CineRank: Movie Rating Predictor

CineRank is an AI-powered movie rating prediction application. It uses a **HistGradientBoostingRegressor** with **Bayesian Target Encoding** to predict IMDb ratings based on movie metadata (Genre, Director, Actor, Year, Duration, and Votes). 

The frontend is built using **Vanilla HTML/CSS/JS** with a premium Bollywood aesthetic, and the backend is served using **FastAPI**.

## ✨ Features
* **Machine Learning Model**: Uses 17 engineered features, including historical statistics, non-linear transformations, and out-of-fold Bayesian target encoding.
* **Accuracy**: Achieves an R² score of ~47%, predicting within ±1 star of the true rating 72% of the time.
* **Premium UI**: Custom 3D tilt effects, dynamic star animations, and floating particles—built entirely without external CSS/JS frameworks.
* **Single Server**: FastAPI serves both the REST API (`/predict`, `/metrics`) and the static frontend, completely eliminating CORS issues.

## 🚀 How to Run the Project

The easiest way to run the project is using the included launcher script, which automatically handles any port conflicts:

1. **Start the Server**: 
   Double-click the `start_server.bat` file in your project folder.
   *(Alternatively, run `py -m uvicorn app:app --host 127.0.0.1 --port 8001` in your terminal).*
   
2. **Open the App**:
   Open your web browser and go to:
   👉 **http://127.0.0.1:8001**

   The animated landing page opens first. The main prediction app is available at:
   👉 **http://127.0.0.1:8001/app**

## 🛠️ Retraining the Model

If you want to tweak the model or the dataset:

1. Open your terminal in the project directory.
2. Run the training script:
   ```cmd
   py train.py
   ```
3. This will process `dataset/IMDb Movies India.csv`, run 5-fold cross-validation, calculate permutation feature importances, and save `model.pkl`, `encoders.pkl`, and `metrics.json`.
4. Restart the server using `start_server.bat` to load the new model.

## 📂 Project Structure
```text
MovieML/
├── dataset/
│   └── IMDb Movies India.csv   # Local dataset file
├── static/
│   ├── landing.html            # Animated movie-themed landing page
│   ├── landing.css             # Landing page styling
│   ├── landing.js              # Landing page motion + redirect logic
│   ├── index.html              # Main UI template
│   ├── style.css               # Main app styling
│   └── app.js                  # Main app logic
├── app.py                      # FastAPI Backend & Static Server
├── train.py                    # ML Training Pipeline
├── requirements.txt            # Python dependencies
├── start_server.bat            # Server launcher script
├── WALKTHROUGH.md              # Full project walkthrough
└── model.pkl / encoders.pkl    # Trained ML artifacts (generated)
```
