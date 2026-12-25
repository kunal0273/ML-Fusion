import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

MODEL_PATH = "models/deberta_ai_detector_hape_finetuned"

class MeanPoolClassifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(768, 2)

    def forward(self, input_ids, attention_mask,**kwargs):
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()

        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts

        pooled = self.dropout(pooled)
        return self.classifier(pooled)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = MeanPoolClassifier(MODEL_PATH)

checkpoint = torch.load(
    f"{MODEL_PATH}/deberta_ai_detector_final_state.pt",
    map_location="cpu"
)

model.load_state_dict(checkpoint)
model.eval()

text = '''The data is presented in JSON format, which includes a document identifier, the full text of the essay, a list of tokens, information about whitespace, and token annotations. The documents were tokenized using the SpaCy English tokenizer.

Token labels are presented in BIO (Beginning, Inner, Outer) format. The PII type is prefixed with “B-” when it is the beginning of an entity. If the token is a continuation of an entity, it is prefixed with “I-”. Tokens that are not PII are labeled “O”.
'''
inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=512
)

with torch.no_grad():
    outputs = model(**inputs)
    probabilities = torch.softmax(outputs, dim=1)

print("Probabilities:", probabilities)
print("Prediction:", probabilities.argmax(dim=1).item())