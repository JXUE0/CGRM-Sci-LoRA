"""Train the version 3 adapter with 4-bit QLoRA, on an NVIDIA GPU or in Google Colab.

    python v3/train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --output out/cgrm-sci-lora-v3

It takes the data of v3/backpacks, which have the calculations and the backpacks with the instructions of CGRM-Lab. --data v3 takes the
calculations with the instructions of `cgrm proxy` instead.

The model learns only from what it has to write: the commands and the final sentence. The instructions, the question and
CGRM's results are shown to it but don't count in the loss.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer, TrainingArguments

HERE = Path(__file__).resolve().parent
SKIP = -100  # a token that doesn't count in the loss


def encode(tokenizer, messages: list[dict], learn: list[int]) -> list[dict]:
    """The conversation in tokens, where only what the model has to write counts in the loss.

    One row holds the whole conversation. Some models write the earlier turns in another way than the last one, and then each
    turn goes in a row of its own.
    """
    rows, ids, labels = [], [], []
    for k in learn:
        prompt = tokenizer.apply_chat_template(messages[:k], add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"]
        answer = tokenizer(messages[k]["content"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        if prompt[:len(ids)] != ids:
            rows.append({"input_ids": ids, "labels": labels})
            ids, labels = [], []
        labels = labels + [SKIP] * (len(prompt) - len(ids)) + answer
        ids = prompt + answer
    return [*rows, {"input_ids": ids, "labels": labels}]


def load(tokenizer, folders: list[Path], split: str) -> Dataset:
    rows = []
    for folder in folders:
        for line in (folder / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            # A wrong command that is there to be corrected isn't in `learn`.
            learn = row.get("learn") or [k for k, m in enumerate(row["messages"]) if m["role"] == "assistant"]
            rows += encode(tokenizer, row["messages"], learn)
    return Dataset.from_list(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--output", default="out/cgrm-sci-lora-v3")
    ap.add_argument("--data", type=Path, nargs="+", default=[HERE / "backpacks"], help="folders with train.jsonl and valid.jsonl")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=5120)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early, to check that everything runs")
    ap.add_argument("--no-4bit", action="store_true", help="load the model whole, also without a GPU")
    args = ap.parse_args()

    gpu = torch.cuda.is_available()
    if not gpu and not args.no_4bit:
        raise SystemExit("4-bit training needs a GPU that PyTorch can use. In Colab: Runtime, Change runtime type, L4 or A100.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train, valid = (load(tokenizer, args.data, split) for split in ("train", "valid"))
    example = train[0]
    print(f"{len(train)} rows. In the first one the model learns to write:\n{tokenizer.decode([t for t in example['labels'] if t != SKIP])}")
    long = [len(r) for r in train["input_ids"] if len(r) > args.max_length]
    if long:
        raise SystemExit(f"{len(long)} rows are longer than {args.max_length} tokens, the longest {max(long)}. Raise --max-length.")

    bf16 = gpu and torch.cuda.is_bf16_supported()
    kind = torch.bfloat16 if bf16 else torch.float16 if gpu else torch.float32
    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=kind)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=kind))
        model = prepare_model_for_kbit_training(model)

    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum, lr_scheduler_type="cosine", warmup_steps=20, logging_steps=10,
            eval_strategy="epoch" if args.max_steps < 0 else "no", save_strategy="epoch", bf16=bf16, fp16=gpu and not bf16, use_cpu=not gpu,
            report_to="none", seed=2027),
        train_dataset=train, eval_dataset=valid, data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=SKIP))
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"The adapter is in {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
