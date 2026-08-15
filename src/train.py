from dataset import load_and_prepare_dataset
import numpy as np
from transformers import AutoModelForAudioClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score

label2id = {
    "neutral": 0,
    "calm": 1,
    "happy": 2,
    "sad": 3,
    "angry": 4,
    "fearful": 5,
    "disgust": 6,
    "surprised": 7,
}
id2label = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprised",
}


audio_classifier = AutoModelForAudioClassification.from_pretrained(
    "facebook/hubert-base-ls960",
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

for param in audio_classifier.hubert.parameters():
    param.requires_grad = False


def compute_metrics(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids

    predictions = np.argmax(logits, axis=-1)

    return {"accuracy": accuracy_score(labels, predictions)}


training_args = TrainingArguments(
    output_dir="./models/hubert-ravdess",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    logging_steps=10,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
)

datasets = load_and_prepare_dataset()

trainer = Trainer(
    model=audio_classifier,
    args=training_args,
    train_dataset=datasets["train_dataset"],
    eval_dataset=datasets["eval_dataset"],
    compute_metrics=compute_metrics,
)

trainer.train()
