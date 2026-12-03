"""Reproduce Demo 2 feature engineering and the held-out split for saved M5."""
from pathlib import Path
import os
import re
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.backend.predictor import predict_m5

REPORTS = ROOT / 'reports' / 'evaluations' / 'M5_eval'
LABELS = [1, 2, 3, 4]
MODEL_PATH = ROOT / 'models' / 'm5.pkl'

def prepare_features(df, med_raw):
    df = df.copy()

    df["age"]    = df["patient_info"].str.extract(r"Age:\s*(\d+)").astype(float)
    df["gender"] = df["patient_info"].str.extract(r"Gender:\s*(\w+)")[0]
    df["race"]   = df["patient_info"].str.extract(r"Race:\s*([A-Z\s]+?)(?:,|$)")[0]


    df["temp"]  = df["initial_vitals"].str.extract(r"Temperature:\s*([\d.]+)").astype(float)
    df["hr"]    = df["initial_vitals"].str.extract(r"Heartrate:\s*([\d.]+)").astype(float)
    df["rr"]    = df["initial_vitals"].str.extract(r"resprate:\s*([\d.]+)").astype(float)
    df["spo2"]  = df["initial_vitals"].str.extract(r"o2sat:\s*([\d.]+)").astype(float)
    df["sbp"]   = df["initial_vitals"].str.extract(r"sbp:\s*([\d.]+)").astype(float)
    df["dbp"]   = df["initial_vitals"].str.extract(r"dbp:\s*([\d.]+)").astype(float)


    df["map"]            = (df["sbp"] + 2 * df["dbp"]) / 3
    df["shock_index"]    = df["hr"] / df["sbp"]
    df["pulse_pressure"] = df["sbp"] - df["dbp"]


    def count_meds(s):

        if pd.isna(s) or not isinstance(s, str):
            return 0
        parts = re.split(r"[;\n,]", s)
        return len([p for p in parts if p.strip()])

    med_df = med_raw.copy()
    med_df["num_meds"] = med_df["past_medication"].apply(count_meds)

    txt = med_df["past_medication"].fillna("").str.lower()


    med_df["has_insulin"]    = txt.str.contains(r"insulin", na=False).astype(int)
    med_df["has_anticoag"]   = txt.str.contains(
        r"heparin|warfarin|apixaban|rivaroxaban|enoxaparin|dabigatran", na=False
    ).astype(int)
    med_df["has_statin"]     = txt.str.contains(
        r"atorvastatin|rosuvastatin|simvastatin|pravastatin|lovastatin", na=False
    ).astype(int)
    med_df["has_bp_med"]     = txt.str.contains(
        r"lisinopril|losartan|metoprolol|amlodipine|atenolol|hydrochlorothiazide|"
        r"carvedilol|valsartan|olmesartan|propranolol", na=False
    ).astype(int)
    med_df["has_steroid"]    = txt.str.contains(
        r"prednisone|methylprednisolone|hydrocortisone|dexamethasone", na=False
    ).astype(int)
    med_df["has_inhaler"]    = txt.str.contains(
        r"albuterol|fluticasone|ipratropium|budesonide|salmeterol|tiotropium", na=False
    ).astype(int)
    med_df["has_opioid"]     = txt.str.contains(
        r"oxycodone|hydrocodone|morphine|fentanyl|tramadol|codeine", na=False
    ).astype(int)
    med_df["has_diuretic"]   = txt.str.contains(
        r"furosemide|bumetanide|spironolactone|torsemide", na=False
    ).astype(int)

    MED_FEATURES = [
        "num_meds", "has_insulin", "has_anticoag", "has_statin",
        "has_bp_med", "has_steroid", "has_inhaler", "has_opioid", "has_diuretic",
    ]


    df = df.merge(med_df[['stay_id'] + MED_FEATURES], on='stay_id', how='left')
    df[MED_FEATURES] = df[MED_FEATURES].fillna(0)
    return df

def load_test():
    path = Path(os.environ.get('TRIAGE_DATA_PATH', str(ROOT / 'dataset/triage_level.csv'))).expanduser()
    clinical = Path(os.environ.get('TRIAGE_CLINICAL_DATA_PATH', str(path.parent / 'clinical_data.csv'))).expanduser()
    df = pd.read_csv(path).dropna(subset=['HPI', 'triage']).copy()
    if not df['triage'].isin(LABELS).all():
        raise ValueError('Expected ESI levels 1 through 4')

    meds = pd.read_csv(clinical, engine='python', on_bad_lines='skip', usecols=['stay_id', 'past_medication'])

    df = prepare_features(df, meds)
    positions = np.arange(len(df))
    _, temporary = train_test_split(positions, test_size=.30, random_state=42, stratify=df['triage'].to_numpy())
    _, test = train_test_split(temporary, test_size=.50, random_state=42, stratify=df['triage'].to_numpy()[temporary])
    return df.iloc[test].reset_index(drop=True)

def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Model not found: {MODEL_PATH}. Run CSE4109final.ipynb first.')
    model = joblib.load(MODEL_PATH)
    if not np.array_equal(model['base'].classes_, [0, 1, 2, 3]):
        raise ValueError('Expected Demo 2 zero-indexed classes [0, 1, 2, 3]')
    return model

def predict(model, df):
    pred, proba = predict_m5(model, df)
    if proba.shape != (len(df), 4):
        raise ValueError('Unexpected predict_proba shape')
    return pred, proba

def chosen_confidence(pred, proba):
    # M5 can choose a level that does not have the highest probability.
    return proba[np.arange(len(pred)), pred - 1]

def predictions():
    df = load_test()
    model = load_model()
    pred, proba = predict(model, df)
    REPORTS.mkdir(parents=True, exist_ok=True)
    return df, model, df['triage'].to_numpy(dtype=int), pred, proba, np.asarray(LABELS)
