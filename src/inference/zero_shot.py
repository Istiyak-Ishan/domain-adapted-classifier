"""
Zero-shot sentiment classification with distilbert-base-uncased.

distilbert-base-uncased has no trained classification head, so we can't
do zero-shot via AutoModelForSequenceClassification (its head is random).
Instead we use the pretrained Masked Language Model head with a cloze
prompt, e.g.:

    "<review>. Overall, this movie was [MASK]."

and compare the probability mass the model assigns to positive vs.
negative words in the [MASK] slot. No labeled data or training used.
"""

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from datasets import load_dataset

MODEL_NAME = "distilbert-base-uncased"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME).to(device)
model.eval()

# Word sets used to score each polarity. Multiple synonyms give a more
# stable signal than a single word pair.
POS_WORDS = ["good", "great", "wonderful", "amazing", "fantastic"]
NEG_WORDS = ["bad", "terrible", "awful", "boring", "disappointing"]

TEMPLATE = "{}. Overall, this movie was {}."

POS_IDS = [tokenizer.convert_tokens_to_ids(w) for w in POS_WORDS]
NEG_IDS = [tokenizer.convert_tokens_to_ids(w) for w in NEG_WORDS]


def zero_shot_predict(text, max_length=256):
    # Leave room for the template tokens when truncating the review.
    prompt = TEMPLATE.format(text, tokenizer.mask_token)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(device)

    mask_positions = (encoded["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_positions) == 0:
        # Review got truncated before the template's [MASK]; fall back
        # to a shorter prefix of the review.
        short_text = tokenizer.decode(
            tokenizer(text, truncation=True, max_length=max_length - 12)["input_ids"],
            skip_special_tokens=True,
        )
        return zero_shot_predict(short_text, max_length=max_length)

    mask_idx = mask_positions[0].item()

    with torch.no_grad():
        logits = model(**encoded).logits

    mask_logits = logits[0, mask_idx]
    probs = torch.softmax(mask_logits, dim=-1)

    pos_score = sum(probs[i].item() for i in POS_IDS)
    neg_score = sum(probs[i].item() for i in NEG_IDS)
    total = pos_score + neg_score

    if pos_score >= neg_score:
        return "Positive", pos_score / total
    return "Negative", neg_score / total


def evaluate_zero_shot(num_samples=500):
    dataset = load_dataset("imdb", split=f"test[:{num_samples}]")
    correct = 0

    for example in dataset:
        pred_label, _ = zero_shot_predict(example["text"])
        true_label = "Positive" if example["label"] == 1 else "Negative"
        correct += int(pred_label == true_label)

    accuracy = correct / len(dataset)
    print(f"Zero-shot accuracy on {len(dataset)} IMDB test samples: {accuracy:.4f}")
    return accuracy


if __name__ == "__main__":
    print("=" * 60)
    print("Zero-Shot Sentiment Classifier (DistilBERT MLM prompting)")
    print("=" * 60)

    while True:
        review = input("\nEnter review (or type quit): ")
        if review.lower() == "quit":
            break
        sentiment, confidence = zero_shot_predict(review)
        print("\nPrediction :", sentiment)
        print(f"Confidence : {confidence:.4f}")

    # Uncomment to run a batch evaluation:
    # evaluate_zero_shot(num_samples=500)