from transformers import Trainer, TrainingArguments

from src.lora.lora_setup import build_lora_model
from src.data.preprocess import load_tokenized_dataset
from src.data.collator import data_collator
from src.training.metrics import compute_metrics

# -----------------------------
# Build Model
# -----------------------------
model = build_lora_model()

# -----------------------------
# Load Dataset
# -----------------------------
dataset = load_tokenized_dataset()

# -----------------------------
# Few-shot Dataset
# -----------------------------
train_dataset = dataset["train"].shuffle(seed=42).select(range(500))
eval_dataset = dataset["test"].select(range(1000))

# -----------------------------
# Training Arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="outputs_fewshot",
    num_train_epochs=3,
    learning_rate=2e-4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    logging_steps=20,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    fp16=True,
    report_to="none"
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# -----------------------------
# Train
# -----------------------------
trainer.train()

# -----------------------------
# Save Model
# -----------------------------
trainer.save_model("saved_model_fewshot")

print("\nFew-shot model saved to saved_model_fewshot/")