# AI-Powered Driving Efficiency Optimizer

## Project Overview

This project uses Machine Learning to predict Electric Vehicle (EV) energy consumption based on driving behavior. The system analyzes factors such as speed, acceleration, terrain, braking frequency, trip distance, and electric vehicle range to estimate energy usage and provide efficiency recommendations.

## Objective

To develop an AI-based system that helps EV drivers optimize energy consumption and improve driving efficiency.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Streamlit
* Joblib

## Dataset

Dataset Used:
Electric Vehicle Population Data

The original dataset contains information about electric vehicles such as manufacturer, model year, EV type, and electric range. Additional driving behavior features were simulated for model training.

## Features

* Predict EV energy consumption
* Classify driving style

  * Efficient
  * Moderate
  * Aggressive
* Generate driving efficiency recommendations
* Interactive Streamlit dashboard

## Machine Learning Model

Algorithm Used:

* Random Forest Regressor

Performance:

* MAE: 1.34
* R² Score: 0.90

## Input Parameters

* Speed (km/h)
* Acceleration (m/s²)
* Terrain Type
* Braking Frequency
* Trip Distance (km)
* Electric Range (km)

## Output

* Predicted Energy Consumption (kWh)
* Driving Style Classification
* Personalized Driving Tips

## Project Structure

EV_Driving_Efficiency_Optimizer/

├── data/

│   ├── Electric_Vehicle_Population_Data.csv

│   └── driving_data.csv

├── models/

│   ├── efficiency_model.pkl

│   └── terrain_encoder.pkl

├── app.py

├── train.py

├── requirements.txt

└── README.md

## How to Run

1. Install dependencies

pip install -r requirements.txt

2. Train the model

python train.py

3. Launch the dashboard

python -m streamlit run app.py

## Future Enhancements

* Real-time vehicle telemetry integration
* Route-based energy optimization
* Weather impact analysis
* Battery health monitoring
* Cloud deployment

## Author

Internship Project – AI-Powered Driving Efficiency Optimizer
