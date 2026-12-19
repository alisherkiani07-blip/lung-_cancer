# Lung Cancer KNN Streamlit App

## Files
- `train_knn.py`: trains the KNN model and saves `lung_cancer_knn.pkl`.
- `app.py`: Streamlit interface for entering survey features and predicting the model class.
- `requirements.txt`: required Python packages.

## Dataset
Use the same `survey lung cancer.csv` dataset referenced in the uploaded notebook. Put it in this folder.
Required target column: `LUNG_CANCER`. The feature columns are listed in `train_knn.py`.
The source dataset convention is 1 = No and 2 = Yes.

## Run on Windows
Open Command Prompt in this folder and run:

```bash
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_knn.py --data "survey lung cancer.csv"
streamlit run app.py
```

The training command creates `lung_cancer_knn.pkl` in the same folder. Keep that file beside `app.py`.

## Important
This is an educational model based on survey data. It is not a medical diagnostic tool.
