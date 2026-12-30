"""完整 PyTorch 训练流程：数据加载、前向/反向/更新、TensorBoard 记录、最佳权重保存。

用法：
    python src/train.py --exp E1
    python src/train.py --exp E2
    python src/train.py --exp E3 --save-global
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import get_linear_schedule_with_warmup

from config import (
    BEST_MODEL, DATA_DIR, E1, E2, E3, LABEL_NAMES, MODEL_CONFIG,
    MODELS_DIR, OUTPUTS_DIR, RUNS_DIR, SEED,
)
from dataset import (
    BertTextDataset, CharTextDataset, build_char_vocab, get_tokenizer,
    load_split, load_vocab, save_vocab, seed_everything,
)
from model import build_model

EXPS = {"E1": E1, "E2": E2, "E3": E3}


def cpu_supports_bf16():
    try:
        return "avx512_bf16" in Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except Exception:
        return False


def evaluate_loader(model, loader, device, is_bert=True, amp_dtype=torch.float32):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            labels = batch["label"] if is_bert else batch[1]
            labels = labels.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype == torch.bfloat16):
                if is_bert:
                    logits = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        token_type_ids=batch["token_type_ids"].to(device),
                    )
                else:
                    logits = model(input_ids=batch[0].to(device))
            loss = criterion(logits.float(), labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["E1", "E2", "E3"], required=True)
    parser.add_argument("--save-global", action="store_true", help="将本实验最佳权重复制到 models/best_model.pth")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = dict(EXPS[args.exp])
    if args.epochs:
        cfg["epochs"] = args.epochs
    exp_name = cfg["name"]
    seed_everything(SEED)
    torch.set_num_threads(5)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = cpu_supports_bf16() and device.type == "cpu"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    log_dir = RUNS_DIR / exp_name
    log_dir.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_split("train"), load_split("validation")
    is_bert = cfg["model"] != "TextCNN"
    bs = cfg["batch_size"]

    if is_bert:
        tok = get_tokenizer()
        train_ds = BertTextDataset(train_df, tok, cfg["max_length"], cfg.get("mask_prob", 0.0) if cfg["augmentation"] else 0.0)
        val_ds = BertTextDataset(val_df, tok, cfg["max_length"], 0.0)
        model = build_model(cfg["model"], cfg).to(device)
        vocab_size = None
    else:
        vocab = build_char_vocab(train_df["text"].tolist())
        save_vocab(vocab)
        train_ds = CharTextDataset(train_df, vocab, cfg["max_length"])
        val_ds = CharTextDataset(val_df, vocab, cfg["max_length"])
        vocab_size = len(vocab)
        model = build_model(cfg["model"], cfg, vocab_size=vocab_size).to(device)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    if is_bert and cfg["model"] == "BertFrozenHead":
        # 冻结主干保持在 eval 模式，仅训练分类头，保证特征稳定
        model.bert.eval()

    criterion = nn.CrossEntropyLoss()
    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_steps = len(train_loader) * cfg["epochs"]
    if cfg.get("warmup_ratio", 0) > 0:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(total_steps * cfg["warmup_ratio"]), num_training_steps=total_steps
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    writer = SummaryWriter(str(log_dir))
    history = []
    best_acc, best_loss, best_epoch = -1.0, 1e9, -1
    print(f"[{exp_name}] device={device} bf16_autocast={use_bf16} train={len(train_ds)} val={len(val_ds)} "
          f"trainable={sum(p.numel() for p in opt_params):,} / {sum(p.numel() for p in model.parameters()):,}", flush=True)

    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        if is_bert and cfg["model"] == "BertFrozenHead":
            model.bert.eval()
        running_loss, correct, total = 0.0, 0, 0
        for step, batch in enumerate(train_loader, 1):
            labels = batch["label"] if is_bert else batch[1]
            labels = labels.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype == torch.bfloat16):
                if is_bert:
                    logits = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        token_type_ids=batch["token_type_ids"].to(device),
                    )
                else:
                    logits = model(input_ids=batch[0].to(device))
            loss = criterion(logits.float(), labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
            if step % 50 == 0 or step == len(train_loader):
                print(f"  {exp_name} epoch {epoch}/{cfg['epochs']} step {step}/{len(train_loader)} "
                      f"loss={running_loss/total:.4f} acc={correct/total:.4f}", flush=True)
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate_loader(model, val_loader, device, is_bert, amp_dtype)
        lr = optimizer.param_groups[0]["lr"]

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("LearningRate", lr, epoch)
        writer.flush()

        rec = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "train_acc": train_acc, "val_acc": val_acc, "lr": lr}
        history.append(rec)
        print(f"[{exp_name}] Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} lr={lr:.2e} "
              f"({time.time()-t0:.0f}s)", flush=True)

        # 按验证集准确率选最佳，同分取验证集 Loss 更低者
        if val_acc > best_acc + 1e-6 or (abs(val_acc - best_acc) <= 1e-6 and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            checkpoint = {
                "model_type": cfg["model"],
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "cfg": cfg,
                "vocab_size": vocab_size,
                "best_epoch": epoch,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "label_names": LABEL_NAMES,
            }
            torch.save(checkpoint, log_dir / "best_model.pth")

    writer.close()
    summary = {
        "exp": exp_name, "cfg": cfg, "history": history,
        "best_epoch": best_epoch, "best_val_acc": best_acc, "best_val_loss": best_loss,
        "trainable_params": sum(p.numel() for p in opt_params),
        "total_params": sum(p.numel() for p in model.parameters()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (log_dir / "training_history.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_global:
        shutil.copy2(log_dir / "best_model.pth", BEST_MODEL)
        model_cfg = {
            "model_name": f"ChnSentiClassifier-{cfg['model']}",
            "model_type": cfg["model"],
            "bert_name": cfg.get("bert_name", "google-bert/bert-base-chinese"),
            "max_length": cfg["max_length"],
            "unfreeze_layers": cfg.get("unfreeze_layers", 0),
            "dropout": cfg["dropout"],
            "vocab_size": vocab_size,
            "label_names": LABEL_NAMES,
            "best_epoch": best_epoch,
            "best_val_acc": best_acc,
            "experiment": exp_name,
            "version": "v1.0",
        }
        MODEL_CONFIG.write_text(json.dumps(model_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] global best model -> {BEST_MODEL}", flush=True)

    print(f"[done] {exp_name} best_epoch={best_epoch} best_val_acc={best_acc:.4f} "
          f"elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
