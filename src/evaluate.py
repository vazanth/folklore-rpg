from sklearn.metrics import classification_report, confusion_matrix
from dataset import load_and_prepare_dataset
from pathlib import Path
from transformers import AutoModelForAudioClassification
import numpy as np
import torch

dataset = load_and_prepare_dataset()

labels = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]

model_path = Path(__file__).parent / "models" / "hubert-ravdess" / "checkpoint-150"

model = AutoModelForAudioClassification.from_pretrained(model_path)

model.eval()
with torch.no_grad():
    inputs = torch.tensor(dataset["eval_dataset"]["input_values"])
    outputs = model(inputs)
    logits = outputs.logits.numpy()

predictions = np.argmax(logits, axis=-1)


# result = confusion_matrix(
#     dataset["eval_dataset"]["labels"], predictions
# )

print(
    classification_report(
        dataset["eval_dataset"]["labels"], predictions, target_names=labels
    )
)
