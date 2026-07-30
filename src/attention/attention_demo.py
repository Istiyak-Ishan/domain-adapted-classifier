from transformers import AutoTokenizer, AutoModel
import torch

MODEL_NAME = "distilbert-base-uncased"


def inspect_attention():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        output_attentions=True,
    )

    sentence = "The cat sat on the mat because it was tired."

    inputs = tokenizer(sentence, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    attentions = outputs.attentions

    print("=" * 60)
    print(f"Number of Transformer Layers: {len(attentions)}")

    first_layer = attentions[0]
    second_layer = attentions[1]

    print(f"First Layer Shape: {first_layer.shape}")
    print(f"Second Layer Shape: {second_layer.shape}")

    print("\nShape meaning:")
    print("(batch_size, num_heads, seq_len, seq_len)")
    print("=" * 60)


if __name__ == "__main__":
    inspect_attention()