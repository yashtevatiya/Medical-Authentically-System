# SISD Pipeline for Touchless Medical Authentication System
import cv2
import pandas as pd
from ultralytics import YOLO
from sqlalchemy import create_engine
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
import os

# 1. Image Authentication (YOLO)
def authenticate_image(image_path):
    # For demo, just check if image exists and return name from filename
    if os.path.exists(image_path):
        name = os.path.splitext(os.path.basename(image_path))[0]
        print(f"Authenticated: {name}")
        return name
    else:
        print("Image not found.")
        return None

# 2. SQL Agent for Prescription Matching
def match_prescription(patient_name):
    # Load CSVs as SQL tables
    engine = create_engine('sqlite://', echo=False)
    med_hist = pd.read_csv('data/medical_history.csv')
    presc = pd.read_csv('data/prescriptions.csv')
    med_hist.to_sql('medical_history', engine, index=False, if_exists='replace')
    presc.to_sql('prescriptions', engine, index=False, if_exists='replace')
    # Query for prescription
    from sqlalchemy import text
    query = text(f"SELECT prescriptions.prescription FROM prescriptions JOIN medical_history ON prescriptions.patient_id = medical_history.patient_id WHERE medical_history.name = :name")
    with engine.connect() as conn:
        result = conn.execute(query, {"name": patient_name}).fetchone()
    if result:
        print(f"Prescription for {patient_name}: {result[0]}")
        return result[0]
    else:
        print("No prescription found.")
        return None

# 3. LoRA Reasoning Model
def medical_reasoning(patient_name, prescription):
    model_name = "prajjwal1/bert-tiny"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(r=4, lora_alpha=16, target_modules=["classifier"], lora_dropout=0.1)
    lora_model = get_peft_model(model, lora_config)
    # Dummy reasoning: classify if prescription matches history
    text = f"{patient_name} needs {prescription}"
    inputs = tokenizer([text], padding=True, truncation=True, return_tensors="pt")
    labels = torch.tensor([1])
    outputs = lora_model(**inputs, labels=labels)
    print(f"Reasoning loss: {outputs.loss.item()}")
    return outputs.loss.item()

# Pipeline Execution
def run_pipeline(image_path):
    name = authenticate_image(image_path)
    if not name:
        return
    prescription = match_prescription(name)
    if not prescription:
        return
    loss = medical_reasoning(name, prescription)
    print(f"Pipeline completed for {name}. Reasoning loss: {loss}")

if __name__ == "__main__":
    # Test with Alice's image
    run_pipeline("data/images/Alice.jpg")
