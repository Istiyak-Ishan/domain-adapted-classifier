from transformers import AutoTokenizer


def inspect_tokenizer(model_name="distilbert-base-uncased"):
    """
    Load a tokenizer and inspect how it converts text into tokens.
    """

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    text = "আমি বাংলাদেশে থাকি।"

    encoding = tokenizer(text)

    print("=" * 60)
    print("Original Text:")
    print(text)

    print("\nTokens:")
    print(tokenizer.tokenize(text))

    print("\nToken IDs:")
    print(encoding["input_ids"])

    print("\nDecoded:")
    print(tokenizer.decode(encoding["input_ids"]))

    print("=" * 60)


if __name__ == "__main__":
    inspect_tokenizer()