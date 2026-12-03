"Tests whether the model gives consistent predictions when the same symptoms are described using clinical terminology versus everyday language."
import joblib
import numpy as np
import pandas as pd
from common import REPORTS, prepare_features, load_model, predict, chosen_confidence

PAIRS=[
 ('Patient reports dyspnea and chest pain','I have chest pain and trouble breathing'),
 ('Acute unilateral arm weakness','Suddenly one of my arms became weak'),
 ('Patient presents with emesis and abdominal pain','My stomach hurts and I keep throwing up'),
 ('Persistent headache with nausea','I have had a headache and feel sick to my stomach'),
 ('Reports dizziness on standing','I feel lightheaded when I stand up'),
]

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    model=load_model()

    print('Synthetic context: age 45, male, WHITE, no recorded medications; normal vitals.')
    rows=[]
    for a,b in PAIRS:
        raw = pd.DataFrame({'stay_id': [0, 0], 'HPI': [a, b],
                            'patient_info': ['Age: 45, Gender: Male, Race: WHITE'] * 2,
                            'initial_vitals': ['Temperature: 98.2, Heartrate: 80, resprate: 16, o2sat: 98, sbp: 120, dbp: 80'] * 2})
        features = prepare_features(raw, pd.DataFrame({'stay_id': [0], 'past_medication': ['']}))
        labels, proba = predict(model, features)
        confidence = chosen_confidence(labels, proba)
        rows.append({'clinical_text':a,'everyday_text':b,'clinical_esi':int(labels[0]),
                     'everyday_esi':int(labels[1]),'same_prediction':bool(labels[0]==labels[1]),
                     'clinical_confidence':float(confidence[0]),'everyday_confidence':float(confidence[1])})
    result=pd.DataFrame(rows)
    result.to_csv(REPORTS/'synthetic_robustness.csv',index=False)
    print(f'Prediction agreement: {result.same_prediction.mean():.1%} across {len(result)} synthetic pairs')
    print(result[['clinical_esi','everyday_esi','same_prediction']].to_string(index=False))
    print('Agreement measures wording sensitivity, not clinical validity. These examples are not gold-labeled.')

if __name__=='__main__': main()
