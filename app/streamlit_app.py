from pathlib import PosixPath

from peft import PeftModel
from streamlit import set_page_config, title, sidebar, text_area, button, spinner, write, error
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import MODEL_NAME, ADAPTERS_PATH


set_page_config(page_title="Fine-tuned Support Assistant", layout="centered")
title("Fine-tuned Customer Support Assistant")

SYSTEM_PROMPT = "You are a helpful customer support assistant."
MAX_NEW_TOKENS = 128


def _load_model (model_name : str, adapters_path : PosixPath):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, device_map="auto")
    if adapters_path.exists():
        model = PeftModel.from_pretrained(model, str(adapters_path))
    return model, tokenizer


model, tokenizer = _load_model(MODEL_NAME, ADAPTERS_PATH)

sidebar.write("Model")
sidebar.write(MODEL_NAME)
sidebar.write("Adapters loaded:")
sidebar.write(str(ADAPTERS_PATH.exists()))

instruction = text_area("Customer message", placeholder="Type a customer support question...")

if button("Generate response"):
    if instruction.strip() == "":
        error("Please enter a message.")
    else:
        try:
            with spinner("Generating..."):
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction},
                ]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            write("### Response")
            write(response)
        except Exception as exc:
            error(f"An error occurred: {exc}")
