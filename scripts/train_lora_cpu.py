"""Short LoRA fine-tune of Whisper-small on CPU (laptop fallback for the Colab notebook).

Same data and label format as notebooks/whisper_lora_colab.ipynb, but sized for a
CPU that is shared with other work: fp32, few threads, small batches with gradient
accumulation, and a fixed budget (max optimizer steps or wall-clock minutes,
whichever comes first). The adapter with the lowest validation loss is kept.

--decoder-only puts LoRA only on the decoder's q_proj/v_proj (self- and
cross-attention). The encoder is then frozen and run without gradients, which
makes a step roughly 3x cheaper on CPU; the full variant also adapts the encoder.

Usage:
    .venv/Scripts/python scripts/train_lora_cpu.py --benchmark 3            # time a few steps, save nothing
    .venv/Scripts/python scripts/train_lora_cpu.py --max-steps 400 --max-minutes 55
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE_MODEL = "openai/whisper-small"


def extract(zip_path: Path, out_dir: Path) -> Path:
    if not (out_dir / "train.jsonl").exists():
        print(f"extracting {zip_path} -> {out_dir}", flush=True)
        zipfile.ZipFile(zip_path).extractall(out_dir)
    return out_dir


def read(data: Path, split: str) -> list[dict]:
    return [json.loads(l) for l in open(data / f"{split}.jsonl", encoding="utf-8") if l.strip()]


class Batcher:
    """Audio -> log-Mel features, text -> labels with the language prefix (as in the notebook)."""

    def __init__(self, processor, data: Path):
        self.fe, self.tok, self.data = processor.feature_extractor, processor.tokenizer, data
        self.sot = self.tok.convert_tokens_to_ids("<|startoftranscript|>")

    def __call__(self, rows: list[dict]) -> dict:
        audio = [sf.read(self.data / r["path"], dtype="float32")[0] for r in rows]
        feats = self.fe(audio, sampling_rate=16000, return_tensors="pt").input_features
        ids = []
        for r in rows:
            self.tok.set_prefix_tokens(language=r["language"], task="transcribe")
            x = self.tok(r["text"]).input_ids[:440]
            ids.append(x[1:] if x[0] == self.sot else x)  # the model prepends the start token itself
        n = max(map(len, ids))
        labels = torch.full((len(ids), n), -100, dtype=torch.long)  # -100 = ignored in the loss
        for i, x in enumerate(ids):
            labels[i, : len(x)] = torch.tensor(x)
        return {"input_features": feats, "labels": labels}


def loss_on(model, batch: dict, decoder_only: bool) -> torch.Tensor:
    if decoder_only:
        with torch.no_grad():  # frozen encoder: no activations kept, no backward pass through it
            enc = model.get_encoder()(batch["input_features"]).last_hidden_state
        return model(encoder_outputs=(enc,), labels=batch["labels"]).loss
    return model(input_features=batch["input_features"], labels=batch["labels"]).loss


def val_loss(model, batcher: Batcher, rows: list[dict], decoder_only: bool, bs: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            tot += float(loss_on(model, batcher(chunk), decoder_only)) * len(chunk)
            n += len(chunk)
    model.train()
    return tot / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=Path("data/lora_export.zip"))
    ap.add_argument("--data", type=Path, default=Path("data/lora_export"))
    ap.add_argument("--out", type=Path, default=Path("models/whisper_lora"))
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--decoder-only", action="store_true")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--max-minutes", type=float, default=55.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--benchmark", type=int, default=0, help="time N optimizer steps and exit")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    data = extract(args.zip, args.data)
    train, val = read(data, "train"), read(data, "val")
    processor = WhisperProcessor.from_pretrained(BASE_MODEL)
    batcher = Batcher(processor, data)

    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = r".*decoder.*\.(q_proj|v_proj)" if args.decoder_only else ["q_proj", "v_proj"]
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, target_modules=targets,
                                             lora_dropout=args.dropout, bias="none"))
    model.print_trainable_parameters()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.benchmark or args.max_steps
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))

    order: list[int] = []
    epoch = 0

    def next_rows() -> list[dict]:
        nonlocal order, epoch
        if len(order) < args.batch:
            order = list(range(len(train)))
            random.shuffle(order)
            epoch += 1
        return [train[order.pop()] for _ in range(args.batch)]

    log = {"setup": {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                     "base_model": BASE_MODEL, "train_clips": len(train), "val_clips": len(val),
                     "trainable_params": sum(p.numel() for p in params)},
           "train_loss": [], "val_loss": []}
    best = math.inf
    if not args.benchmark:
        v0 = val_loss(model, batcher, val, args.decoder_only, args.batch)
        log["val_loss"].append({"step": 0, "loss": v0})
        print(f"step 0 val loss {v0:.4f}", flush=True)
    t0 = time.time()
    step, running = 0, []
    while step < total and (time.time() - t0) / 60 < args.max_minutes:
        for _ in range(args.accum):
            loss = loss_on(model, batcher(next_rows()), args.decoder_only) / args.accum
            loss.backward()
            running.append(float(loss) * args.accum)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        mins = (time.time() - t0) / 60
        if args.benchmark:
            print(f"step {step}: {mins * 60 / step:.1f} s/step, loss {running[-1]:.3f}", flush=True)
            continue
        if step % 10 == 0:
            log["train_loss"].append({"step": step, "loss": float(np.mean(running)), "minutes": round(mins, 2)})
            print(f"step {step} epoch {epoch} loss {np.mean(running):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{mins:.1f} min ({mins * 60 / step:.1f} s/step)", flush=True)
            running = []
        if step % args.eval_every == 0 or step >= total or mins >= args.max_minutes:
            v = val_loss(model, batcher, val, args.decoder_only, args.batch)
            log["val_loss"].append({"step": step, "loss": v})
            print(f"step {step} val loss {v:.4f}{'  (best, saved)' if v < best else ''}", flush=True)
            if v < best:
                best = v
                model.save_pretrained(args.out)
                processor.save_pretrained(args.out)
                log["best_step"] = step

    if args.benchmark:
        return
    log.update(steps=step, epochs_seen=round(step * args.batch * args.accum / len(train), 2),
               minutes=round((time.time() - t0) / 60, 1), best_val_loss=best)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps({k: log[k] for k in ("steps", "epochs_seen", "minutes", "best_val_loss", "best_step")}, indent=2))


if __name__ == "__main__":
    main()
