# Touchless Medical Authentication System

## Overview
A production-ready system for touchless login authentication in medical environments. Combines YOLO-based image authentication, SQL agent for secure data retrieval, and LoRA-finetuned vision-language models for domain-specific medical reasoning.

## Features
- **Touchless Login**: Authenticate users via facial images (YOLO placeholder).
- **Prescription Matching**: Securely match new prescriptions with patient medical history using SQL agent.
- **Medical Reasoning**: Fine-tuned (LoRA) tiny LLM for accurate, domain-specific reasoning.
- **Modular SISD Pipeline**: Each step processes one input at a time for reliability and scalability.

## Project Structure
```
├── data/
│   ├── medical_history_generator.py
│   ├── prescription_generator.py
│   ├── image_generator.py
│   ├── medical_history.csv
│   ├── prescriptions.csv
│   └── images/
├── models/
│   ├── __init__.py
│   └── medical_reasoning_lora.py
├── pipeline/
│   └── medical_auth_pipeline.py
├── requirements.txt
└── README.md
```

## Setup Instructions
1. **Clone the repository**
2. **Create and activate a Python virtual environment**
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Generate test data**
   ```bash
   python data/medical_history_generator.py
   python data/prescription_generator.py
   python data/image_generator.py
   ```
5. **Run the authentication pipeline**
   ```bash
   python pipeline/medical_auth_pipeline.py
   ```

## How It Works
1. **Image Authentication**: Checks for user image and extracts name (YOLO placeholder).
2. **SQL Agent**: Matches prescription to patient using SQLite in-memory database.
3. **LoRA Reasoning**: Uses a tiny LLM (BERT-tiny) with LoRA for medical reasoning.
4. **Logging**: All steps are logged for traceability and debugging.

## Customization
- Replace YOLO placeholder with actual YOLO model for real facial recognition.
- Integrate with real medical databases and prescription systems.
- Swap tiny LLM for a larger, domain-specific model as needed.

## License
MIT

## Authors
- Yash Chaudhary
