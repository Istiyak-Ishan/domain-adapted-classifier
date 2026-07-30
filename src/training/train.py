from transformers import Trainer, TrainingArguments

from src.lora.lora_setup import build_lora_model
from src.data.preprocess import load_tokenized_dataset
from src.data.collator import data_collator
from src.training.metrics import compute_metrics
from src.training.save_results import save_json


# ------------------------
# Load model
# ------------------------

model = build_lora_model()


# ------------------------
# Load dataset
# ------------------------

dataset = load_tokenized_dataset()


# ------------------------
# Training Arguments
# ------------------------

training_args = TrainingArguments(

    output_dir="outputs",

    num_train_epochs=2,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=16,

    learning_rate=2e-4,

    weight_decay=0.01,

    logging_steps=100,

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True,

    fp16=True,

    report_to="none"

)


# ------------------------
# Trainer
# ------------------------

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=dataset["train"],

    eval_dataset=dataset["test"],

    data_collator=data_collator,

    compute_metrics=compute_metrics

)


# ------------------------
# Train
# ------------------------

train_result = trainer.train()


# ------------------------
# Save LoRA model
# ------------------------

trainer.save_model("saved_model")


# ------------------------
# Evaluate
# ------------------------

eval_metrics = trainer.evaluate()


# ------------------------
# Save metrics
# ------------------------

save_json(

    train_result.metrics,

    "train_metrics.json"

)

save_json(

    eval_metrics,

    "eval_metrics.json"

)

save_json(

    trainer.state.log_history,

    "log_history.json"

)

print("\nEverything saved successfully!")