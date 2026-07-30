from src.lora.lora_setup import build_lora_model

model = build_lora_model()

print()

for name, param in model.named_parameters():

    if param.requires_grad:

        print(name)