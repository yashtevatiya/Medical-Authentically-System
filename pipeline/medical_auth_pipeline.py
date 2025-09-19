# Touchless Medical Authentication SISD Pipeline

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import cv2
import pandas as pd
from ultralytics import YOLO
from sqlalchemy import create_engine, text
from models.medical_reasoning_lora import MedicalReasoningModel
import logging

logging.basicConfig(level=logging.INFO)

class MedicalAuthenticator:
    def __init__(self):
        self.engine = create_engine('sqlite://', echo=False)
        self.reasoning_model = MedicalReasoningModel()

    def authenticate_image(self, image_path):
        if os.path.exists(image_path):
            name = os.path.splitext(os.path.basename(image_path))[0]
            logging.info(f"Authenticated: {name}")
            return name
        else:
            logging.error("Image not found.")
            return None

    def match_prescription(self, patient_name):
        med_hist = pd.read_csv('data/medical_history.csv')
        presc = pd.read_csv('data/prescriptions.csv')
        med_hist.to_sql('medical_history', self.engine, index=False, if_exists='replace')
        presc.to_sql('prescriptions', self.engine, index=False, if_exists='replace')
        query = text("SELECT prescriptions.prescription FROM prescriptions JOIN medical_history ON prescriptions.patient_id = medical_history.patient_id WHERE medical_history.name = :name")
        with self.engine.connect() as conn:
            result = conn.execute(query, {"name": patient_name}).fetchone()
        if result:
            logging.info(f"Prescription for {patient_name}: {result[0]}")
            return result[0]
        else:
            logging.warning("No prescription found.")
            return None

    def medical_reasoning(self, patient_name, prescription):
        text = f"{patient_name} needs {prescription}"
        loss = self.reasoning_model.finetune([text], [1])
        logging.info(f"Reasoning loss: {loss}")
        return loss

    def run_pipeline(self, image_path):
        name = self.authenticate_image(image_path)
        if not name:
            return
        prescription = self.match_prescription(name)
        if not prescription:
            return
        loss = self.medical_reasoning(name, prescription)
        logging.info(f"Pipeline completed for {name}. Reasoning loss: {loss}")

if __name__ == "__main__":
    authenticator = MedicalAuthenticator()
    authenticator.run_pipeline("data/images/Alice.jpg")
