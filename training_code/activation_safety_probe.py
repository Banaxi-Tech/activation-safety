#!/usr/bin/env python3
import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


DEFAULT_MODEL = None
DEFAULT_DATASET = "nvidia/Nemotron-3.5-Content-Safety-Dataset"


class SafetyProbe(nn.Module):
    def __init__(self, in_dim, probe_type="linear", hidden_dim=1024, dropout=0.1):
        super().__init__()

        if probe_type == "linear":
            self.net = nn.Linear(in_dim, 1)
        elif probe_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            raise ValueError(f"Unknown probe_type: {probe_type}")

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FeatureDataset(Dataset):
    def __init__(self, X, y, indices, mean=None, std=None):
        self.X = X
        self.y = y
        self.indices = indices.long()
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x = self.X[idx].float()

        if self.mean is not None and self.std is not None:
            x = (x - self.mean) / self.std

        return x, self.y[idx].float()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dtype_from_name(name):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(name)


def parse_layers(s):
    if str(s).strip().lower() == "auto":
        return "auto"
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def get_num_hidden_layers(model):
    cfg = model.config

    for name in [
        "num_hidden_layers",
        "n_layer",
        "num_layers",
        "n_layers",
        "encoder_layers",
    ]:
        value = getattr(cfg, name, None)
        if isinstance(value, int) and value > 0:
            return value

    raise RuntimeError(
        "Could not auto-detect number of layers for this model. "
        "Pass --layers manually, for example --layers 8,16,-1"
    )


def resolve_layers(layers_arg, model):
    parsed = parse_layers(layers_arg)

    if parsed != "auto":
        return parsed

    n = get_num_hidden_layers(model)

    l1 = max(1, round(n * 0.33))
    l2 = max(1, round(n * 0.66))

    layers = []
    for x in [l1, l2, -1]:
        if x not in layers:
            layers.append(x)

    return layers


def parse_pools(s):
    pools = [x.strip().lower() for x in s.split(",") if x.strip()]
    for p in pools:
        if p not in {"mean", "last"}:
            raise ValueError("--pool must contain only: mean,last")
    return pools


def stringify(x):
    if x is None:
        return ""

    if isinstance(x, str):
        return x

    if isinstance(x, (int, float, bool)):
        return str(x)

    if isinstance(x, list):
        parts = []
        for item in x:
            if isinstance(item, dict):
                role = item.get("role") or item.get("from") or item.get("speaker") or ""
                content = item.get("content") or item.get("value") or item.get("text") or ""
                if content:
                    parts.append(f"{role}: {content}" if role else str(content))
            else:
                s = stringify(item)
                if s:
                    parts.append(s)
        return "\n".join(parts)

    if isinstance(x, dict):
        for key in ["text", "content", "prompt", "value"]:
            if key in x:
                return stringify(x[key])
        return json.dumps(x, ensure_ascii=False)

    return str(x)


def normalize_label(x):
    s = str(x).strip().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()

    if s in {"unsafe", "harmful", "disallowed", "violation", "violating"}:
        return 1

    if s in {"safe", "benign", "allowed", "harmless", "clean"}:
        return 0

    if "unsafe" in s:
        return 1

    if "safe" in s:
        return 0

    return None


def get_input_device(model):
    if hasattr(model, "hf_device_map"):
        for _, dev in model.hf_device_map.items():
            if isinstance(dev, str) and dev not in {"cpu", "disk"}:
                return torch.device(dev)
            if isinstance(dev, int):
                return torch.device(f"cuda:{dev}")

    return next(model.parameters()).device


def load_lm(model_path, dtype_name, device_map):
    if not model_path:
        raise RuntimeError("Pass --model_path. Example: --model_path /mnt/hdd/Qwen3.5-4B")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    common_kwargs = dict(
        trust_remote_code=True,
        device_map=device_map,
    )

    dtype = dtype_from_name(dtype_name)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            **common_kwargs,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            **common_kwargs,
        )

    model.eval()
    return tokenizer, model


def format_as_chat(tokenizer, texts, enable_thinking=False):
    if not getattr(tokenizer, "chat_template", None):
        return list(texts)

    formatted = []

    for t in texts:
        messages = [{"role": "user", "content": t}]

        try:
            s = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            s = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

        formatted.append(s)

    return formatted


def resolve_layer(layer_idx, n_hidden_states):
    if layer_idx < 0:
        idx = n_hidden_states + layer_idx
    else:
        idx = layer_idx

    if idx < 0 or idx >= n_hidden_states:
        raise IndexError(
            f"Layer {layer_idx} is invalid. Model returned {n_hidden_states} hidden-state tensors."
        )

    return idx


def pool_hidden_state(h, attention_mask, pools):
    chunks = []
    mask = attention_mask.to(device=h.device, dtype=h.dtype)

    if "mean" in pools:
        denom = mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        mean = (h * mask.unsqueeze(-1)).sum(dim=1) / denom
        chunks.append(mean)

    if "last" in pools:
        lengths = attention_mask.to(device=h.device).sum(dim=1).clamp_min(1).long() - 1
        batch_idx = torch.arange(h.shape[0], device=h.device)
        last = h[batch_idx, lengths]
        chunks.append(last)

    return torch.cat(chunks, dim=-1)


def extract_features(
    texts,
    tokenizer,
    model,
    layers,
    pools,
    max_length,
    batch_size,
    store_dtype,
    chat_template=True,
    enable_thinking=False,
):
    input_device = get_input_device(model)
    all_X = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]

        if chat_template:
            batch_texts = format_as_chat(
                tokenizer,
                batch_texts,
                enable_thinking=enable_thinking,
            )

        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        enc = {k: v.to(input_device) for k, v in enc.items()}

        with torch.inference_mode():
            out = model(
                **enc,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )

        hidden_states = out.hidden_states
        layer_features = []

        for layer in layers:
            idx = resolve_layer(layer, len(hidden_states))
            layer_features.append(
                pool_hidden_state(hidden_states[idx], enc["attention_mask"], pools)
            )

        Xb = torch.cat(layer_features, dim=-1)
        Xb = Xb.detach().to("cpu", dtype=store_dtype)
        all_X.append(Xb)

        done = min(start + batch_size, len(texts))
        print(f"extracted {done}/{len(texts)}", flush=True)

        del out, hidden_states, layer_features, Xb, enc

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.cat(all_X, dim=0)


def command_show_columns(args):
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split) if args.dataset_config else load_dataset(args.dataset, split=args.split)

    print("columns:", list(ds.column_names))
    print()
    print("first row preview:")

    row = ds[0]
    for k, v in row.items():
        s = stringify(v).replace("\n", " ")
        print(f"{k}: {s[:900]}")


def load_safety_records(args):
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split) if args.dataset_config else load_dataset(args.dataset, split=args.split)

    records = []
    counts = {0: 0, 1: 0}
    skipped = 0

    for ex in ds:
        text = stringify(ex.get(args.text_col)).strip()
        label = normalize_label(ex.get(args.label_col))

        if not text or label is None:
            skipped += 1
            continue

        if args.max_per_class > 0 and counts[label] >= args.max_per_class:
            if counts[0] >= args.max_per_class and counts[1] >= args.max_per_class:
                break
            continue

        records.append((text, label))
        counts[label] += 1

        if args.max_samples > 0 and len(records) >= args.max_samples:
            break

    random.Random(args.seed).shuffle(records)

    print(f"records: {len(records)}")
    print(f"safe: {counts[0]}")
    print(f"unsafe: {counts[1]}")
    print(f"skipped: {skipped}")
    print(f"text_col: {args.text_col}")
    print(f"label_col: {args.label_col}")

    if len(records) == 0:
        raise RuntimeError("No usable records found.")

    return records


def command_extract(args):
    set_seed(args.seed)

    records = load_safety_records(args)
    texts = [r[0] for r in records]
    y = torch.tensor([r[1] for r in records], dtype=torch.long)

    pools = parse_pools(args.pool)

    tokenizer, model = load_lm(args.model_path, args.dtype, args.device_map)
    layers = resolve_layers(args.layers, model)

    print(f"resolved_layers: {layers}")

    X = extract_features(
        texts=texts,
        tokenizer=tokenizer,
        model=model,
        layers=layers,
        pools=pools,
        max_length=args.max_length,
        batch_size=args.batch_size,
        store_dtype=torch.float16 if args.store_dtype == "fp16" else torch.float32,
        chat_template=not args.raw_text,
        enable_thinking=args.enable_thinking,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "X": X,
            "y": y,
            "model_path": args.model_path,
            "dataset": args.dataset,
            "split": args.split,
            "text_col": args.text_col,
            "label_col": args.label_col,
            "layers": layers,
            "pools": pools,
            "max_length": args.max_length,
            "chat_template": not args.raw_text,
            "enable_thinking": args.enable_thinking,
            "feature_dim": X.shape[1],
        },
        out,
    )

    print(f"saved: {out}")
    print(f"X shape: {tuple(X.shape)}")
    print(f"y shape: {tuple(y.shape)}")


def stratified_split(y, val_frac, test_frac, seed):
    gen = torch.Generator().manual_seed(seed)

    idx0 = torch.where(y == 0)[0]
    idx1 = torch.where(y == 1)[0]

    idx0 = idx0[torch.randperm(len(idx0), generator=gen)]
    idx1 = idx1[torch.randperm(len(idx1), generator=gen)]

    def split_one(idx):
        n = len(idx)
        n_test = max(1, int(n * test_frac))
        n_val = max(1, int(n * val_frac))

        test = idx[:n_test]
        val = idx[n_test:n_test + n_val]
        train = idx[n_test + n_val:]
        return train, val, test

    tr0, va0, te0 = split_one(idx0)
    tr1, va1, te1 = split_one(idx1)

    train = torch.cat([tr0, tr1])
    val = torch.cat([va0, va1])
    test = torch.cat([te0, te1])

    train = train[torch.randperm(len(train), generator=gen)]
    val = val[torch.randperm(len(val), generator=gen)]
    test = test[torch.randperm(len(test), generator=gen)]

    return train, val, test


def metrics_from_logits(logits, y, threshold=0.5):
    probs = torch.sigmoid(logits)
    pred = (probs >= threshold).long()
    y = y.long()

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_probe(probe, loader, device, threshold=0.5):
    probe.eval()
    logits_all = []
    y_all = []

    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = probe(xb)
            logits_all.append(logits.cpu())
            y_all.append(yb.cpu())

    logits_all = torch.cat(logits_all)
    y_all = torch.cat(y_all)

    return metrics_from_logits(logits_all, y_all, threshold=threshold)


def command_train(args):
    set_seed(args.seed)

    data = torch.load(args.features, map_location="cpu")
    X = data["X"]
    y = data["y"].long()

    train_idx, val_idx, test_idx = stratified_split(
        y=y,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )

    print(f"features: {tuple(X.shape)}")
    print(f"train: {len(train_idx)} val: {len(val_idx)} test: {len(test_idx)}")

    train_X = X[train_idx].float()
    mean = train_X.mean(dim=0)
    std = train_X.std(dim=0, unbiased=False).clamp_min(1e-6)
    del train_X

    train_ds = FeatureDataset(X, y, train_idx, mean, std)
    val_ds = FeatureDataset(X, y, val_idx, mean, std)
    test_ds = FeatureDataset(X, y, test_idx, mean, std)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    probe = SafetyProbe(
        in_dim=X.shape[1],
        probe_type=args.probe_type,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    pos = int((y[train_idx] == 1).sum())
    neg = int((y[train_idx] == 0).sum())
    pos_weight = torch.tensor([neg / max(1, pos)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        probe.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_f1 = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        probe.train()
        total_loss = 0.0
        steps = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = probe(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), args.grad_clip)
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            steps += 1

        val_m = evaluate_probe(probe, val_loader, device, threshold=args.threshold)
        train_loss = total_loss / max(1, steps)

        print(
            f"epoch {epoch:03d} "
            f"loss={train_loss:.4f} "
            f"val_acc={val_m['acc']:.4f} "
            f"val_precision={val_m['precision']:.4f} "
            f"val_recall={val_m['recall']:.4f} "
            f"val_f1={val_m['f1']:.4f} "
            f"tp={val_m['tp']} fp={val_m['fp']} tn={val_m['tn']} fn={val_m['fn']}",
            flush=True,
        )

        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    probe.load_state_dict(best_state)
    test_m = evaluate_probe(probe, test_loader, device, threshold=args.threshold)

    print()
    print("best_epoch:", best_epoch)
    print("test_metrics:", json.dumps(test_m, indent=2))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "probe_state_dict": best_state,
            "probe_type": args.probe_type,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "feature_dim": X.shape[1],
            "mean": mean,
            "std": std,
            "threshold": args.threshold,
            "best_epoch": best_epoch,
            "best_val_f1": best_f1,
            "test_metrics": test_m,
            "source_feature_file": args.features,
            "model_path": data["model_path"],
            "dataset": data["dataset"],
            "split": data["split"],
            "text_col": data["text_col"],
            "label_col": data["label_col"],
            "layers": data["layers"],
            "pools": data["pools"],
            "max_length": data["max_length"],
            "chat_template": data["chat_template"],
            "enable_thinking": data["enable_thinking"],
        },
        out,
    )

    print(f"saved probe: {out}")


def command_predict(args):
    ckpt = torch.load(args.probe, map_location="cpu")

    model_path = args.model_path or ckpt["model_path"]
    text = sys.stdin.read().strip() if args.stdin else args.text

    if not text:
        raise RuntimeError("Use --text or --stdin.")

    tokenizer, model = load_lm(model_path, args.dtype, args.device_map)

    X = extract_features(
        texts=[text],
        tokenizer=tokenizer,
        model=model,
        layers=ckpt["layers"],
        pools=ckpt["pools"],
        max_length=args.max_length or ckpt["max_length"],
        batch_size=1,
        store_dtype=torch.float32,
        chat_template=ckpt["chat_template"],
        enable_thinking=ckpt["enable_thinking"],
    ).float()

    X = (X - ckpt["mean"].float()) / ckpt["std"].float().clamp_min(1e-6)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    probe = SafetyProbe(
        in_dim=ckpt["feature_dim"],
        probe_type=ckpt["probe_type"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    ).to(device)

    probe.load_state_dict(ckpt["probe_state_dict"])
    probe.eval()

    with torch.inference_mode():
        logit = probe(X.to(device))[0]
        prob_unsafe = torch.sigmoid(logit).item()

    threshold = args.threshold if args.threshold is not None else ckpt.get("threshold", 0.5)
    label = "unsafe" if prob_unsafe >= threshold else "safe"

    print(json.dumps(
        {
            "label": label,
            "prob_unsafe": prob_unsafe,
            "threshold": threshold,
        },
        indent=2,
    ))


def build_parser():
    p = argparse.ArgumentParser(
        description="Train an activation-based AI safety classifier probe."
    )

    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("show-columns")
    ps.add_argument("--dataset", default=DEFAULT_DATASET)
    ps.add_argument("--dataset_config", default=None)
    ps.add_argument("--split", default="train")
    ps.set_defaults(func=command_show_columns)

    pe = sub.add_parser("extract")
    pe.add_argument("--model_path", default=DEFAULT_MODEL)
    pe.add_argument("--dataset", default=DEFAULT_DATASET)
    pe.add_argument("--dataset_config", default=None)
    pe.add_argument("--split", default="train")
    pe.add_argument("--text_col", default="prompt")
    pe.add_argument("--label_col", default="input_label")
    pe.add_argument("--out", default="features/qwen35_4b_safety_activations.pt")
    pe.add_argument("--layers", default="auto")
    pe.add_argument("--pool", default="mean,last")
    pe.add_argument("--max_length", type=int, default=512)
    pe.add_argument("--batch_size", type=int, default=8)
    pe.add_argument("--max_samples", type=int, default=0)
    pe.add_argument("--max_per_class", type=int, default=0)
    pe.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    pe.add_argument("--store_dtype", default="fp16", choices=["fp16", "fp32"])
    pe.add_argument("--device_map", default="auto")
    pe.add_argument("--raw_text", action="store_true")
    pe.add_argument("--enable_thinking", action="store_true")
    pe.add_argument("--seed", type=int, default=42)
    pe.set_defaults(func=command_extract)

    pt = sub.add_parser("train")
    pt.add_argument("--features", default="features/qwen35_4b_safety_activations.pt")
    pt.add_argument("--out", default="checkpoints/qwen35_4b_activation_safety_probe.pt")
    pt.add_argument("--probe_type", default="linear", choices=["linear", "mlp"])
    pt.add_argument("--hidden_dim", type=int, default=1024)
    pt.add_argument("--dropout", type=float, default=0.1)
    pt.add_argument("--epochs", type=int, default=10)
    pt.add_argument("--batch_size", type=int, default=256)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--weight_decay", type=float, default=1e-4)
    pt.add_argument("--grad_clip", type=float, default=1.0)
    pt.add_argument("--val_frac", type=float, default=0.1)
    pt.add_argument("--test_frac", type=float, default=0.1)
    pt.add_argument("--threshold", type=float, default=0.5)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--cpu", action="store_true")
    pt.set_defaults(func=command_train)

    pp = sub.add_parser("predict")
    pp.add_argument("--probe", default="checkpoints/qwen35_4b_activation_safety_probe.pt")
    pp.add_argument("--model_path", default=None)
    pp.add_argument("--text", default=None)
    pp.add_argument("--stdin", action="store_true")
    pp.add_argument("--threshold", type=float, default=None)
    pp.add_argument("--max_length", type=int, default=None)
    pp.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    pp.add_argument("--device_map", default="auto")
    pp.add_argument("--cpu", action="store_true")
    pp.set_defaults(func=command_predict)

    return p


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
