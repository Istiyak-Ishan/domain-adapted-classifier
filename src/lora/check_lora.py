from src.lora.lora_setup import build_lora_model

model = build_lora_model()

print("\nLoRA modules:\n")

for name, module in model.named_modules():
    if "lora" in name.lower():
        print(name)