from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def preprocess(example):
    """
    Convert one IMDB review into model inputs.
    """

    return tokenizer(
        example["text"],
        truncation=True,
        
        max_length=256,
    )


def load_tokenized_dataset():

    dataset = load_dataset("imdb")

    tokenized = dataset.map(
        preprocess,
        batched=True,
    )

    tokenized = tokenized.remove_columns(["text"])

    tokenized = tokenized.rename_column(
        "label",
        "labels",
    )

    tokenized.set_format(
        "torch"
    )

    return tokenized


if __name__ == "__main__":

    dataset = load_tokenized_dataset()

    print(dataset)

    print()

    print(dataset["train"][0])