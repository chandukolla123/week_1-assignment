# Project  — Bank Marketing Dataset (Week 1 Assignment)

## Dataset
Bank Marketing Dataset from UCI / Kaggle  
bank.csv (semicolon separated)
https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset

Place your CSV in: data/raw/bank.csv

## How to run
1. Create & activate venv
py -3 -m venv .venv
.venv\Scripts\activate
2. pip install -r requirements.txt
3. From project root:

   python src/main.py --dataset_csv data/raw/bank.csv

## Outputs
- plots/  (histograms, boxplots, heatmap, countplots)
- data/processed/processed_bank.csv

This pipeline performs:
- EDA
- Missing value cleaning
- Outlier handling (IQR)
- Feature engineering
- Scaling numeric features
