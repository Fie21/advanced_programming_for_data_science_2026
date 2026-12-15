"""LoRA fine-tune a small chat model, then merge the adapter into the base model."""
import json
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen3-0.6B")
DATA_FILE = os.getenv("DATA_FILE", "/work/data/train.jsonl")
OUT_DIR = os.getenv("OUT_DIR", "/work/outputs/merged")
EPOCHS = float(os.getenv("EPOCHS", "8"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "2"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                messages = json.loads(line)["messages"]
                assert any(m["role"] == "assistant" for m in messages)
                assert all(isinstance(m["content"], str) for m in messages)
            except Exception:
                sys.exit(f"{path} line {number}: expected "
                         '{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}')
            rows.append(messages)
    if not rows:
        sys.exit(f"{path} has no examples")
    return rows


def prompt_ids(tok, messages):
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def encode(tok, rows):
    """One training example per assistant turn; loss only on the assistant's reply."""
    examples, skipped = [], 0
    for messages in rows:
        for i, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prompt = prompt_ids(tok, messages[:i])
            answer = tok(message["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            if len(prompt) + len(answer) > MAX_TOKENS:
                skipped += 1
                continue
            examples.append({"input_ids": prompt + answer,
                             "labels": [-100] * len(prompt) + answer})
    if skipped:
        print(f"Skipped {skipped} examples longer than {MAX_TOKENS} tokens")
    if not examples:
        sys.exit("No usable examples; raise MAX_TOKENS or shorten the data")
    return examples


def collate(pad_id):
    def fn(batch):
        width = max(len(x["input_ids"]) for x in batch)
        def pad(seq, value):
            return seq + [value] * (width - len(seq))
        return {
            "input_ids": torch.tensor([pad(x["input_ids"], pad_id) for x in batch]),
            "attention_mask": torch.tensor([pad([1] * len(x["input_ids"]), 0) for x in batch]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
        }
    return fn


@torch.no_grad()
def answer(model, tok, question):
    ids = torch.tensor([prompt_ids(tok, [{"role": "user", "content": question}])], device=model.device)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=80,
                         do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    set_seed(42)
    rows = load_rows(DATA_FILE)
    gpu = torch.cuda.is_available()
    print(f"Base model: {BASE_MODEL} | examples: {len(rows)} | device: {'GPU' if gpu else 'CPU'}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    if gpu:
        model.to("cuda")

    questions = [next(m["content"] for m in r if m["role"] == "user")
                 for r in rows[:: max(1, len(rows) // 3)][:3]]
    model.eval()
    before = [answer(model, tok, q) for q in questions]

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="/tmp/checkpoints", num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
            logging_steps=10, save_strategy="no", report_to="none",
            bf16=gpu and torch.cuda.is_bf16_supported()),
        train_dataset=encode(tok, rows),
        data_collator=collate(pad_id),
    ).train()

    model = model.merge_and_unload()
    model.eval()
    for q, old in zip(questions, before):
        print(f"\nQ: {q}\n  before: {old}\n  after:  {answer(model, tok, q)}")

    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"\nMerged model saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
