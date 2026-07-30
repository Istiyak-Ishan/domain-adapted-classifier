from transformers import AutoModelForSequenceClassification
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)

MODEL_NAME = "distilbert-base-uncased"


def build_lora_model():

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        target_modules=["q_lin", "v_lin"],
    )

    model = get_peft_model(model, config)

    model.print_trainable_parameters()

    return model


if __name__ == "__main__":
    build_lora_model()