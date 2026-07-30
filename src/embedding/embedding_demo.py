from transformers import AutoTokenizer
from transformers import AutoModel

import torch


def inspect_embeddings():

    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )

    model = AutoModel.from_pretrained(
        "distilbert-base-uncased"
    )

    text = "I love Artificial Intelligence."

    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    embeddings = outputs.last_hidden_state

    print("=" * 60)
    print("Input IDs Shape:")
    print(inputs["input_ids"].shape)

    print("\nEmbedding Shape:")
    print(embeddings.shape)

    print("\nFirst Token Embedding:")
    print(embeddings[0][0][:10])

    print("=" * 60)


if __name__ == "__main__":
    inspect_embeddings()