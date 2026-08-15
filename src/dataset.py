from typing import cast
from datasets import Audio, DatasetDict, load_dataset
from transformers import AutoFeatureExtractor

feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")


# padded/truncated the data for hubert
def preprocess_function(examples):
    try:
        audios = [x["array"] for x in examples["audio"]]
        result = feature_extractor(
            audios,
            sampling_rate=examples["audio"][0]["sampling_rate"],
            max_length=64000,
            padding="max_length",
            truncation=True,
        )
        result["labels"] = examples["labels"]
        return dict(result)
    except Exception as e:
        print("Error", e)


def load_and_prepare_dataset():
    # loading the dataset
    data_set = load_dataset("narad/ravdess", trust_remote_code=True)
    data_set = cast(DatasetDict, data_set)

    # sampling the data to 16khz
    data_set = data_set.cast_column("audio", Audio(sampling_rate=16000))

    dataset_train = data_set["train"]

    train_dataset = dataset_train.filter(lambda x: int(x["speaker_id"]) <= 20)
    eval_dataset = dataset_train.filter(lambda x: int(x["speaker_id"]) > 20)

    train_result = train_dataset.map(preprocess_function, batched=True)
    eval_result = eval_dataset.map(preprocess_function, batched=True)

    return {"train_dataset": train_result, "eval_dataset": eval_result}
