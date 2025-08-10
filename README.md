# Crime Prediction and Analysis using AI/ML

This project predicts crime types and visualizes crime hotspots using Python's AI/ML capabilities.

## Features
- Data preprocessing & cleaning
- Machine Learning model training
- Crime type prediction
- Interactive heatmap of crime locations
- Easily extendable for new datasets

## Tech Stack
- Python
- Pandas, NumPy, scikit-learn
- Folium (interactive mapping)
- Matplotlib, Seaborn

## How to Run

1. **Clone the repository**
```bash
git clone https://github.com/<your-username>/crime-prediction-analysis.git
cd crime-prediction-analysis
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Train the Model**
```bash
python src/train_model.py
```

4. **Predict a Crime Type**
```bash
python src/predict.py
```

5. **Generate Crime Map**
```bash
python src/crime_map.py
```
Open `crime_map.html` in your browser to see the interactive map.

## Dataset
Dataset should include:
- `Crime_Type` (target variable)
- `Latitude`
- `Longitude`
- Other relevant features (time, location, etc.)

## License
MIT License
