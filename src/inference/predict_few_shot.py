import torch

from peft import PeftModel

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ------------------------------------
# Device
# ------------------------------------

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"

)


# ------------------------------------
# Base model
# ------------------------------------

base_model = AutoModelForSequenceClassification.from_pretrained(

    "distilbert-base-uncased",

    num_labels=2

)


# ------------------------------------
# Load LoRA adapter
# ------------------------------------

model = PeftModel.from_pretrained(

    base_model,

    "saved_model_fewshot"

)

model.to(device)

model.eval()


# ------------------------------------
# Tokenizer
# ------------------------------------

tokenizer = AutoTokenizer.from_pretrained(

    "distilbert-base-uncased"

)


labels = {

    0: "Negative",

    1: "Positive"

}


# ------------------------------------
# Prediction Function
# ------------------------------------

def predict(text):

    encoded = tokenizer(

        text,

        return_tensors="pt",

        truncation=True,

        padding=True,

        max_length=256

    )

    encoded = {

        key: value.to(device)

        for key, value in encoded.items()

    }

    with torch.no_grad():

        outputs = model(**encoded)

    probabilities = torch.softmax(

        outputs.logits,

        dim=1

    )

    confidence, prediction = torch.max(

        probabilities,

        dim=1

    )

    return (

        labels[prediction.item()],

        confidence.item()

    )


# ------------------------------------
# Interactive CLI
# ------------------------------------

if __name__ == "__main__":

    print("=" * 60)

    print("Movie Review Sentiment Classifier")

    print("=" * 60)

    while True:

        review = input("\nEnter review (or type quit): ")

        if review.lower() == "quit":

            break

        sentiment, confidence = predict(review)

        print()

        print("Prediction :", sentiment)

        print(f"Confidence: {confidence:.4f}")