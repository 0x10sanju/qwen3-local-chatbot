from transformers import pipeline

model_path:str = "hf-models/qwen3-1.7b"

pipe = pipeline(
    "text-generation",
    model_path
)

prompt:str = input("Whats in your mind? ")
response:str = pipe(prompt, max_new_tokens=512)

print(response[0]["generated_text"])
