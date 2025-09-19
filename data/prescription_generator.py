# Data generation for prescriptions
import pandas as pd

def generate_prescriptions():
    data = [
        {'prescription_id': 101, 'patient_id': 1, 'prescription': 'Metformin'},
        {'prescription_id': 102, 'patient_id': 2, 'prescription': 'Salbutamol'},
        {'prescription_id': 103, 'patient_id': 3, 'prescription': 'Multivitamins'}
    ]
    df = pd.DataFrame(data)
    df.to_csv('data/prescriptions.csv', index=False)
    print('Prescription data saved.')

if __name__ == "__main__":
    generate_prescriptions()
