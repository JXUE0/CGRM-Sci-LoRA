"""Train the version 3 adapter with 4-bit QLoRA, on an NVIDIA GPU or in Google Colab.

    python v3/train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --output out/cgrm-sci-lora-v3

It takes the data of the calculations and those of the backpacks. Give --data v3 or --data v3/backpacks for only one of them.

The model learns only from what it has to write: the commands and the final sentence. The instructions, the question and
CGRM's results are shown to it but don't count in the loss.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

HERE = Path(__file__).resolve().parent


def turns(batch: dict) -> dict:
    """One row for each thing that the model writes, with all that comes before it as the prompt."""
    out: dict = {"prompt": [], "completion": []}
    for row, messages in enumerate(batch["messages"]):
        # A wrong command that is there to be corrected isn't in `learn`.
        learn = batch["learn"][row] if "learn" in batch else [k for k, m in enumerate(messages) if m["role"] == "assistant"]
        for k, message in enumerate(messages):
            if k in learn:
                out["prompt"].append(messages[:k])
                out["completion"].append([message])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--output", default="out/cgrm-sci-lora-v3")
    ap.add_argument("--data", type=Path, nargs="+", default=[HERE, HERE / "backpacks"], help="folders with train.jsonl and valid.jsonl")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early, to check that everything runs")
    ap.add_argument("--no-4bit", action="store_true", help="load the model whole, also without a GPU")
    args = ap.parse_args()

    gpu = torch.cuda.is_available()
    if not gpu and not args.no_4bit:
        raise SystemExit("4-bit training needs a GPU that PyTorch can use. In Colab: Runtime, Change runtime type, L4 or A100.")

    def rows(split: str):
        files = [load_dataset("json", data_files=str(folder / f"{split}.jsonl"), split="train") for folder in args.data]
        return concatenate_datasets([f.map(turns, batched=True, remove_columns=f.column_names) for f in files])

    data = {"train": rows("train").shuffle(seed=2027), "valid": rows("valid")}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    bf16 = gpu and torch.cuda.is_bf16_supported()
    kind = torch.bfloat16 if bf16 else torch.float16 if gpu else torch.float32
    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=kind)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=kind))
        model = prepare_model_for_kbit_training(model)

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=args.output, num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum, lr_scheduler_type="cosine", warmup_steps=20, logging_steps=10,
            eval_strategy="epoch" if args.max_steps < 0 else "no", save_strategy="epoch", bf16=bf16, fp16=gpu and not bf16, use_cpu=not gpu,
            max_length=args.max_length, report_to="none", seed=2027),
        train_dataset=data["train"], eval_dataset=data["valid"], processing_class=tokenizer,
        peft_config=LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    # A look at what counts in the loss. If the question shows up here, the installed TRL reads the data in another way.
    batch = trainer.data_collator([trainer.train_dataset[0]])
    learned = tokenizer.decode([t for t in batch["labels"][0].tolist() if t != -100])
    print(f"{len(trainer.train_dataset)} rows. In the first one the model learns to write:\n{learned}")
    if "<res>" in learned or "NEVER" in learned:
        raise SystemExit("The prompt counts in the loss. Update TRL: pip install -U trl")

    cut = sum(len(r["input_ids"]) >= args.max_length for r in trainer.train_dataset)
    if cut:
        print(f"{cut} rows are longer than {args.max_length} tokens and lose their end. Raise --max-length.")

    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"The adapter is in {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
