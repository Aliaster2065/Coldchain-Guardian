# ColdChain Guardian — MLOps Learning Prototype

## Overview

This repository contains a learning prototype developed to understand the basic machine learning and MLOps workflow for a refrigerator fault detection system.

The prototype uses simulated refrigerator sensor readings to train a machine learning model that classifies readings as either normal or faulty.

**Note:** This is an experimental learning project, not the final ColdChain Guardian group project. It uses synthetic data and should not be considered a real-world refrigerator monitoring system.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- MLflow
- Joblib

## Project Workflow

The prototype demonstrates the following stages:

1. **Data Generation:** Generate 1,000 simulated refrigerator sensor readings.
2. **Data Validation:** Check the dataset for missing values, duplicates, inconsistent labels, invalid ranges, and timestamp issues.
3. **Model Training:** Train a Random Forest classifier using sensor-related features.
4. **Model Evaluation:** Evaluate the model using accuracy, precision, recall, F1 score, and a confusion matrix.
5. **Experiment Tracking:** Use MLflow to record training parameters, metrics, and model artifacts.
6. **Model Saving:** Save the trained model using Joblib.
7. **Inference:** Load the saved model and use new sensor readings to detect refrigerator faults.

## Project Structure

```text
DevOps Project/
│
├── data/
│   └── refrigerator_readings.csv
│
├── models/
│   └── fault_detector.joblib
│
├── src/
│   ├── simulator.py
│   ├── validate.py
│   ├── train.py
│   └── predict.py
│
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Clone the repository:

```bash
git clone https://github.com/Aliaster2065/Coldchain-Guardian.git
cd Coldchain-Guardian
```

Create a virtual environment:

```bash
py -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
py -m pip install -r requirements.txt
```

## Running the Prototype

Run the following commands from the project root directory.

**1. Generate simulated data**

```powershell
py src/simulator.py
```

**2. Validate the dataset**

```powershell
py src/validate.py
```

**3. Train and evaluate the model**

```powershell
py src/train.py
```

**4. Make a prediction using the trained model**

```powershell
py src/predict.py
```

## MLflow Experiment Tracking

The prototype uses MLflow to track model training experiments.

To open the MLflow dashboard:

```powershell
py -m mlflow ui --backend-store-uri "sqlite:///mlflow.db" --host 127.0.0.1 --port 5000
```

Open the following address in a browser:

http://127.0.0.1:5000

The experiments compare different Random Forest configurations, including models trained with 100 and 200 trees.

## Example Results

The initial experiments achieved:

- Accuracy: 98.5%
- Algorithm: Random Forest
- Experiments tracked: 100 trees and 200 trees

These results are based entirely on simulated data and a test split from that dataset. They do not demonstrate real-world model performance.

## Use of AI Assistance

ChatGPT was used as a development and learning assistant during this prototype. It helped with generating simulated data, drafting and troubleshooting code, explaining concepts, and understanding the ML/MLOps workflow.

The project was developed as a hands-on learning exercise to understand how the different components work together.

## Future Learning Areas

The prototype currently focuses on the core ML workflow. Potential next stages for further exploration include:

- Building an API to serve model predictions.
- Integrating a dashboard.
- Monitoring incoming data and model performance.
- Exploring model updates and retraining workflows.

---

**Purpose:** Educational MLOps prototype and learning reference.