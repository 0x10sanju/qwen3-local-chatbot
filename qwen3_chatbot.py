from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from atexit import register
import torch
from typing import TypedDict, List
from sys import exit
from re import sub, DOTALL
from time import sleep


@register
def quit() -> None:
    print("Exiting the program")

class HintDICT(TypedDict):
    role:str
    content:str

model_path = "hf-models/qwen3-1.7b"

quantize_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=quantize_config,
    device_map="auto"
)

def chatbot() -> None:
    messages:List[HintDICT] = [
    {"role":"system","content":"You are a calm, reasonable and helpful assistant."},
    {"role":"user","content":""}
    ]

    user_input:str = input("You: ")
    if user_input.lower() in ["exit","quit"]:
        exit()
    messages[1]["content"] = user_input

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_tensors = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **input_tensors,
            temperature=0.8,
            top_p=0.9,
            max_new_tokens=2048,
            pad_token_id=tokenizer.eos_token_id
        )
    prototype = tokenizer.decode(output[0][input_tensors["input_ids"].shape[1]:], skip_special_tokens=True)
    prototype = sub(r"<think>.*?</think>", "",prototype, flags=DOTALL).strip()

    def typing_effect(characters:str=prototype,timer:float=0.01):
        for ch in characters:
            sleep(timer)
            print(ch,end="",flush=True)
        print()

    typing_effect()

if __name__ == "__main__":
    while True:
        chatbot()