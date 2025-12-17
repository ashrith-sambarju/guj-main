# Gujarat Summit: Anomaly Detection System Documentation

## Project Structure Overview
The following image provides a visual representation of the repository organization and file hierarchy as viewed in the development environment:
(https://github.com/user-attachments/assets/31a44b43-f1ef-41a4-a93a-0e2c17d18602)

## Input Data Specification
The system requires a specific directory layout within the 'data' folder for successful ingestion. Refer to the image below for the mandatory sub-folder organization (Daywise, DTRWise, and Eventswise) and file naming conventions:
(https://github.com/user-attachments/assets/f73539a8-715f-4c3c-ab31-fc536212cec8)

## Detailed Directory and File Analysis

### Core Execution and Logic
* main.py: Serves as the primary entry point for the application. It orchestrates the end-to-end pipeline, including data loading, model training for AE-LSTM and Isolation Forest, and the generation of final anomaly results.
* rules.py: Implements post-modeling business logic. This script applies specific domain-defined thresholds to the raw model outputs to classify anomalies and minimize false positives.
* config.py: Centralizes all global variables, hyperparameters, and directory path definitions to ensure consistency across the system.

### Machine Learning Models
* models/ae_lstm.py: Defines the Deep Learning architecture. It utilizes an Autoencoder with Long Short-Term Memory (LSTM) layers to capture temporal dependencies and flag deviations based on reconstruction error.
* models/iforest.py: Implements the Isolation Forest algorithm. This provides a statistical approach to detect outliers by isolating points in a high-dimensional feature space.

### Data Engineering and Validation
* data_loader.py: Manages the ingestion of CSV and Excel datasets. It handles the initial preprocessing, data cleaning, and preparation of tensors for model consumption.
* features.py: Executes the feature engineering pipeline. It calculates rolling statistics, standard deviations, and consumption deltas necessary for identifying irregular patterns.
* dtr_injector.py: A specialized utility used for testing. It injects controlled synthetic anomalies into datasets to validate the detection sensitivity of the models.
* dtr_validation.py: Contains the logic for performance measurement. It evaluates model accuracy and generates the validation reports found in the outputs directory.

## Setup and Execution Protocol

### 1. Environment Initialization
Create a local virtual environment to isolate project dependencies:
python -m venv venv
.\venv\Scripts\activate

### 2. Dependency Installation
Install the required libraries as specified in the requirements manifest:
pip install -r requirements.txt

### 3. Execution
Ensure that the /data and /outputs folders exist in the root directory before running the script:
python main.py

## Important Note on Version Control
To optimize repository performance and maintain data privacy, the following components are excluded from Git tracking via .gitignore:
* The venv/ directory (Environment binaries).
* The data/ directory (Raw CSV/Excel datasets).
* The outputs/ directory (Generated .pt model weights and .csv result logs).