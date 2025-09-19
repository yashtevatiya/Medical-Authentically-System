# LoRA finetuning for medical reasoning
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

class MedicalReasoningModel:
    def __init__(self, model_name="prajjwal1/bert-tiny"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        self.model = prepare_model_for_kbit_training(self.model)
        lora_config = LoraConfig(r=4, lora_alpha=16, target_modules=["classifier"], lora_dropout=0.1)
        self.lora_model = get_peft_model(self.model, lora_config)

    def finetune(self, texts, labels):
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        labels = torch.tensor(labels)
        outputs = self.lora_model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()
        return loss.item()

if __name__ == "__main__":
    model = MedicalReasoningModel()
    texts = ["Diabetes patient needs Metformin", "Asthma patient needs Salbutamol", "Healthy patient needs Multivitamins"]
    labels = [1, 1, 0]
    loss = model.finetune(texts, labels)
    print(f"LoRA finetuning step completed. Loss: {loss}")
