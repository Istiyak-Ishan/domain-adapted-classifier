from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
)

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

collator = DataCollatorWithPadding(
    tokenizer
)

examples = [

    tokenizer("I love AI."),

    tokenizer("Transformers are amazing."),

    tokenizer(
        "This is a much longer sentence that contains significantly more words."
    )

]

batch = collator(examples)

print(batch["input_ids"].shape)

print(batch["attention_mask"])