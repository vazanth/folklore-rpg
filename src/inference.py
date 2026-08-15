from pathlib import Path
import torch
from dataset import preprocess_function
import librosa
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import numpy as np


model_path = Path(__file__).parent / "models" / "hubert-ravdess" / "checkpoint-150"
feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")


model = AutoModelForAudioClassification.from_pretrained(model_path)


def predict_emotion(audio_path):
    (audio_array, sample_rate) = librosa.load(audio_path, sr=16000)

    inputs = feature_extractor(
        audio_array,
        sampling_rate=sample_rate,
        max_length=64000,
        padding="max_length",
        truncation=True,
    )

    input_values = inputs["input_values"]

    with torch.no_grad():
        input_tensor = torch.tensor(input_values)
        outputs = model(input_tensor)
        logits = outputs.logits

    probs = torch.softmax(logits, dim=-1).squeeze()
    best_index = int(torch.argmax(probs, dim=-1).item())
    best_emotion = model.config.id2label[best_index]
    confidence = probs[best_index].item()

    return {"emotion": best_emotion, "confidence": confidence}


if __name__ == "__main__":
    import glob

    wav_files = glob.glob(
        r"C:\Users\vasan\.cache\huggingface\datasets\downloads\extracted\**\*.wav",
        recursive=True,
    )
    if wav_files:
        print("Testing audio clip:", wav_files[0])
        result = predict_emotion(wav_files[0])
        print("Predicted Emotion Output:", result)
