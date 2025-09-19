# Data generation for medical history
import pandas as pd

def generate_medical_history():
    data = [
        {'patient_id': 1, 'name': 'Alice', 'history': 'Diabetes, Hypertension'},
        {'patient_id': 2, 'name': 'Bob', 'history': 'Asthma'},
        {'patient_id': 3, 'name': 'Charlie', 'history': 'None'}
    ]
    df = pd.DataFrame(data)
    df.to_csv('data/medical_history.csv', index=False)
    print('Medical history data saved.')

if __name__ == "__main__":
    generate_medical_history()
