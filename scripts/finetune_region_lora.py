"""Region- & Category-Aware LoRA/QLoRA Fine-Tuning & Sharded Inference for BLP-2027 Task 2.

Designed for Remote Linux GPU Servers and Multi-Account Kaggle Notebooks (2xT4 / P100 / A100):
  - Explicit (lang, region, category) Geo-Cultural persona conditioning (including Doha, Qatar)
  - Optional 4-bit QLoRA (--load-in-4bit) for 7B-14B+ models on 16GB/32GB Kaggle GPUs
  - Optional dynamic BM25 in-domain few-shot exemplars (--num-shots)
  - Multi-account inference sharding (--shard-id / --num-shards) + merge_predictions.py
  - Orthographic & Unicode guardrail post-processing + official format_checker validation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep.dataset import LANGUAGES, load_split, write_jsonl  # noqa: E402
from src.data_prep.prompts import build_geo_cultural_prompt  # noqa: E402
from src.postprocess.guardrails import clean_answer, write_submission_jsonl  # noqa: E402
from src.retrieval.bm25_retriever import RegionalBM25Retriever  # noqa: E402


def encode_sft_example(row: dict, tokenizer, retriever: RegionalBM25Retriever | None, num_shots: int, max_len: int):
    exemplars = (
        retriever.retrieve(row["question"], row["lang"], row["region"], row["category"], top_k=num_shots, exclude_id=row["id"])
        if retriever and num_shots > 0
        else None
    )
    prompt_msgs = build_geo_cultural_prompt(row, exemplars=exemplars)
    full_msgs = prompt_msgs + [{"role": "assistant", "content": row["answer"]}]

    prompt_ids = tokenizer.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
    full_ids = tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]

    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


@torch.no_grad()
def generate_answers(
    model,
    tokenizer,
    eval_rows: list[dict],
    retriever: RegionalBM25Retriever | None,
    num_shots: int,
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    model.eval()
    tokenizer.padding_side = "left"
    outputs: list[str] = []

    for start in tqdm(range(0, len(eval_rows), batch_size), desc="Generating"):
        batch = eval_rows[start : start + batch_size]
        texts = []
        for row in batch:
            exemplars = (
                retriever.retrieve(row["question"], row["lang"], row["region"], row["category"], top_k=num_shots, exclude_id=row["id"])
                if retriever and num_shots > 0
                else None
            )
            msgs = build_geo_cultural_prompt(row, exemplars=exemplars)
            texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for row, seq in zip(batch, gen):
            raw = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            outputs.append(clean_answer(raw, row["lang"]))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Region-aware LoRA/QLoRA SFT & sharded inference.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--subtasks", nargs="+", default=["2B"], choices=["2A", "2B"])
    parser.add_argument("--langs", nargs="+", default=list(LANGUAGES), choices=list(LANGUAGES))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "external" / "blp27_task2" / "data"))
    parser.add_argument("--eval-split", choices=["dev", "dev_test"], default="dev")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "region_lora"))
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true", help="Enable NF4 QLoRA (recommended for Kaggle T4/P100)")
    parser.add_argument("--num-shots", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--shard-id", type=int, default=0, help="0-indexed shard for multi-account parallel inference")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel inference shards")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_all = load_split(args.data_dir, "train", "all")
    dev_all = load_split(args.data_dir, "dev", "all")
    eval_all = load_split(args.data_dir, args.eval_split, "all")
    retriever = RegionalBM25Retriever(train_all) if args.num_shots > 0 else None

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        if args.load_in_4bit
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_preds: list[dict] = []
    short_name = args.model_name.split("/")[-1].lower()

    for sub in args.subtasks:
        lang_groups = [[l] for l in args.langs] if sub == "2A" else [args.langs]
        for group in lang_groups:
            tag = f"{sub}_{'_'.join(group)}"
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                torch_dtype=dtype,
                quantization_config=quant_cfg,
                device_map="auto",
            )

            if not args.zero_shot:
                if args.load_in_4bit:
                    model = prepare_model_for_kbit_training(model)
                tr_rows = [r for r in train_all if r["lang"] in group]
                dv_rows = [r for r in dev_all if r["lang"] in group]
                tr_ds = Dataset.from_list([encode_sft_example(r, tokenizer, retriever, args.num_shots, args.max_length) for r in tr_rows])
                dv_ds = Dataset.from_list([encode_sft_example(r, tokenizer, retriever, args.num_shots, args.max_length) for r in dv_rows])

                lora_cfg = LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, lora_cfg)
                targs = TrainingArguments(
                    output_dir=str(out_dir / f"ckpt_{tag}"),
                    num_train_epochs=args.epochs,
                    learning_rate=args.lr,
                    lr_scheduler_type="cosine",
                    warmup_ratio=0.05,
                    per_device_train_batch_size=args.batch_size,
                    per_device_eval_batch_size=args.batch_size,
                    gradient_accumulation_steps=args.grad_accum,
                    bf16=(dtype == torch.bfloat16),
                    fp16=(dtype == torch.float16),
                    eval_strategy="epoch",
                    save_strategy="epoch",
                    load_best_model_at_end=True,
                    logging_steps=50,
                    report_to="none",
                )
                trainer = Trainer(
                    model=model,
                    args=targs,
                    train_dataset=tr_ds,
                    eval_dataset=dv_ds,
                    data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
                )
                trainer.train()

            target_rows = [r for r in eval_all if r["lang"] in group]
            if args.num_shards > 1:
                target_rows = [r for idx, r in enumerate(target_rows) if idx % args.num_shards == args.shard_id]

            answers = generate_answers(model, tokenizer, target_rows, retriever, args.num_shots, args.max_new_tokens, args.eval_batch_size)
            model_id = f"{short_name}-region-2a-{group[0]}" if sub == "2A" else f"{short_name}-region-2b-unified"
            for row, ans in zip(target_rows, answers):
                all_preds.append({"id": row["id"], "subtask": sub, "lang": row["lang"], "answer": ans, "model": model_id})

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.num_shards > 1:
        shard_path = out_dir / f"preds_shard_{args.shard_id}_of_{args.num_shards}.jsonl"
        write_jsonl(all_preds, shard_path)
        print(f"Saved shard predictions ({len(all_preds):,} rows) to {shard_path}. Merge with scripts/merge_predictions.py.")
    else:
        write_submission_jsonl(
            rows=all_preds,
            out_jsonl_path=out_dir / "task.jsonl",
            zip_path=out_dir / "task.zip",
            test_file=Path(args.data_dir) / args.eval_split / "all.jsonl",
            official_repo_dir=PROJECT_ROOT / "external" / "blp27_task2",
        )
        print(f"Saved validated predictions to {out_dir / 'task.jsonl'} and {out_dir / 'task.zip'}")


if __name__ == "__main__":
    main()
