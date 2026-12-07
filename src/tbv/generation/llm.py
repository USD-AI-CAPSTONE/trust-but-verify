"""Load the generator LLM (Qwen2.5-7B-Instruct, optionally 4-bit) and run batched greedy generation."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def load_llm(name=DEFAULT_MODEL, load_in_4bit=True):
    """Load the model and tokenizer; 4-bit NF4 quantisation lets the 7B model fit on a 16 GB T4."""
    # decoder-only models must be left-padded for batched generation
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    kwargs = {"device_map": "auto"}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=dtype)
    else:
        kwargs["dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate(model, tokenizer, messages, max_new_tokens=300, batch_size=8):
    """Greedy-decode one reply per chat (a list of {role, content} dicts)."""
    prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
    replies = []
    for i in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        # keep only the newly generated tokens, not the prompt
        replies += tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [r.strip() for r in replies]
