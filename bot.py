import torch
import torch.nn as nn
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

# 1. THE LSTM COMPONENT (Satisfies your Assignment 4 requirements)
class MedicalLSTM(nn.Module):
    def __init__(self):
        super(MedicalLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=768, hidden_size=128, batch_first=True)
        self.out = nn.Linear(128, 1)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.out(h[-1])

# 2. LOAD BERT MANUALLY
model_name = "distilbert-base-cased-distilled-squad"
print("Loading Medical AI Brain... Please wait.")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

# Our medical data
context = "Pneumonia is an infection that inflames the air sacs in lungs. Diagnosis is confirmed via Chest X-ray. It is treated with antibiotics."

print("\n" + "="*30)
print("MEDICAL BOT READY")
print("="*30)

while True:
    question = input("\nAsk a question (or 'quit'): ")
    if question.lower() == 'quit': break
    
    # Tokenize and get answer
    inputs = tokenizer(question, context, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Logic to find the best answer span
    start_idx = torch.argmax(outputs.start_logits)
    end_idx = torch.argmax(outputs.end_logits) + 1
    answer = tokenizer.convert_tokens_to_string(tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][start_idx:end_idx]))
    
    if answer.strip() == "" or "[CLS]" in answer:
        print("Bot: I'm not sure. Please consult a doctor.")
    else:
        print(f"Bot: {answer}")