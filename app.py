"""
Streamlit demo for the DistilBERT + LoRA sentiment classifier.

Lets a person type a movie review, pick which of the three trained approaches
to run (Zero-Shot / Few-Shot / Fine-Tuned), and shows:
  - the predicted sentiment + confidence score
  - a token-importance plot showing which words drove the prediction

Note on the importance plot: for Few-Shot/Fine-Tuned it's the classifier's
own last-layer [CLS] attention (averaged over heads) -- a quick, honest
heuristic for "what the model looked at", not a formal attribution method
like SHAP/Integrated Gradients. For Zero-Shot, it's the raw mask-slot
probability the MLM head assigned to each candidate word.

Run from the project root (needs saved_model/ and saved_model_fewshot/ to
already exist):

    streamlit run app.py
"""

import matplotlib.pyplot as plt
import streamlit as st
import torch

from peft import PeftModel
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODEL_NAME = "distilbert-base-uncased"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same word lists / template as src/inference/zero_shot.py
POS_WORDS = ["good", "great", "wonderful", "amazing", "fantastic"]
NEG_WORDS = ["bad", "terrible", "awful", "boring", "disappointing"]
TEMPLATE = "{}. Overall, this movie was {}."


# --------------------------------------------------------------------------
# Cached model loaders -- each loads once per session, not once per click
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading zero-shot model...")
def load_zero_shot():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    pos_ids = [tokenizer.convert_tokens_to_ids(w) for w in POS_WORDS]
    neg_ids = [tokenizer.convert_tokens_to_ids(w) for w in NEG_WORDS]
    return tokenizer, model, pos_ids, neg_ids


@st.cache_resource(show_spinner="Loading classifier...")
def load_classifier(adapter_dir):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, output_attentions=True
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.to(device)
    model.eval()
    return tokenizer, model


# --------------------------------------------------------------------------
# Prediction + interpretability
# --------------------------------------------------------------------------

def predict_zero_shot(text, max_length=256):
    tokenizer, model, pos_ids, neg_ids = load_zero_shot()
    prompt = TEMPLATE.format(text, tokenizer.mask_token)
    encoded = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=max_length
    ).to(device)

    mask_pos = (encoded["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_pos) == 0:
        # Review got truncated before the template's [MASK]; fall back to a
        # shorter prefix, same as src/inference/zero_shot.py.
        short_text = tokenizer.decode(
            tokenizer(text, truncation=True, max_length=max_length - 12)["input_ids"],
            skip_special_tokens=True,
        )
        return predict_zero_shot(short_text, max_length=max_length)
    mask_idx = mask_pos[0].item()

    with torch.no_grad():
        logits = model(**encoded).logits

    probs = torch.softmax(logits[0, mask_idx], dim=-1)
    pos_scores = {w: probs[i].item() for w, i in zip(POS_WORDS, pos_ids)}
    neg_scores = {w: probs[i].item() for w, i in zip(NEG_WORDS, neg_ids)}

    pos_total = sum(pos_scores.values())
    neg_total = sum(neg_scores.values())
    total = pos_total + neg_total

    label = "Positive" if pos_total >= neg_total else "Negative"
    confidence = (pos_total if label == "Positive" else neg_total) / total

    importance = {**pos_scores, **neg_scores}  # candidate word -> mask-slot probability
    return label, confidence, importance


def predict_classifier(text, adapter_dir, max_length=256):
    tokenizer, model = load_classifier(adapter_dir)
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=max_length
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)

    probs = torch.softmax(outputs.logits, dim=1)
    confidence, prediction = torch.max(probs, dim=1)
    label = "Positive" if prediction.item() == 1 else "Negative"

    # Token importance: last layer's attention FROM the [CLS] token, averaged
    # over heads -- shows which tokens the classifier attended to most.
    attentions = outputs.attentions[-1][0]           # (num_heads, seq_len, seq_len)
    cls_attention = attentions[:, 0, :].mean(dim=0)   # (seq_len,) averaged over heads

    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
    skip = {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token}
    importance = {
        tok: score.item()
        for tok, score in zip(tokens, cls_attention)
        if tok not in skip
    }

    return label, confidence.item(), importance


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def plot_importance(importance, title, top_k=12):
    items = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_k]
    words = [w for w, _ in items][::-1]
    scores = [s for _, s in items][::-1]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(words))))
    ax.barh(words, scores, color="#4c72b0")
    ax.set_xlabel("Importance score")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------

st.set_page_config(page_title="DistilBERT Sentiment Demo", layout="centered")
st.title("Movie Review Sentiment Classifier")
st.caption("DistilBERT + LoRA -- Zero-Shot vs Few-Shot vs Fine-Tuned")

method = st.sidebar.radio(
    "Method",
    ["Fine-Tuned", "Few-Shot", "Zero-Shot"],
    help=(
        "Fine-Tuned: LoRA adapter trained on the full IMDB train split (saved_model/).\n"
        "Few-Shot: LoRA adapter trained on 500 examples (saved_model_fewshot/).\n"
        "Zero-Shot: MLM cloze-prompt, no training."
    ),
)

review = st.text_area("Enter a movie review", height=150, placeholder="Type a review here...")
analyze_clicked = st.button("Analyze", type="primary")

if analyze_clicked:
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        with st.spinner("Running inference..."):
            if method == "Zero-Shot":
                label, confidence, importance = predict_zero_shot(review)
                plot_title = "Mask-slot probability by candidate word"
            elif method == "Few-Shot":
                label, confidence, importance = predict_classifier(review, "saved_model_fewshot")
                plot_title = "Token importance ([CLS] attention, last layer)"
            else:
                label, confidence, importance = predict_classifier(review, "saved_model")
                plot_title = "Token importance ([CLS] attention, last layer)"

        col1, col2 = st.columns(2)
        col1.metric("Prediction", label)
        col2.metric("Confidence", f"{confidence:.1%}")
        st.progress(confidence)

        st.subheader("What drove this prediction")
        fig = plot_importance(importance, plot_title)
        st.pyplot(fig)