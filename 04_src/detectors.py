"""Detector backends with one interface: fit, save, load, score(texts, mode).

mode = "trunc"  : one score from the first max_len tokens (the baseline's setting)
mode = "window" : the highest score over windows of `size` tokens with `stride` (for long passages)

Backends
  hf   : Hugging Face model fine-tuned on a GPU (the real study)
  mock : offline stand-in (character n-gram logistic regression). Used only by the demo. No downloads, no cost.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from common import windows


class MockDetector:
    """Offline stand-in for the demo. Tokens are whitespace words."""

    def __init__(self, max_len=256, size=256, stride=128, seed=42):
        self.max_len, self.size, self.stride, self.seed = max_len, size, stride, seed

    def fit(self, texts, labels, val_texts=None, val_labels=None, out_dir=None, cfg_model=None, fp16=False):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=40000)
        X = self.vec.fit_transform([self._trunc(t) for t in texts])
        self.clf = LogisticRegression(max_iter=300, C=4.0, random_state=self.seed).fit(X, labels)
        return self

    def _trunc(self, t):
        return " ".join(str(t).split()[: self.max_len])

    def _p(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))[:, 1]

    def score(self, texts, mode="trunc"):
        texts = [str(t) for t in texts]
        if any(not t.strip() for t in texts):
            raise ValueError("Empty text passed to the detector. Filter with common.nonempty() first.")
        if mode == "trunc":
            return self._p([self._trunc(t) for t in texts])
        out = []
        for t in texts:
            ws = windows(t.split(), self.size, self.stride)
            out.append(float(self._p([" ".join(w) for w in ws]).max()))
        return np.array(out)

    def save(self, d: Path):
        Path(d).mkdir(parents=True, exist_ok=True)
        pickle.dump(self, open(Path(d) / "mock.pkl", "wb"))

    @staticmethod
    def load(d: Path):
        return pickle.load(open(Path(d) / "mock.pkl", "rb"))


class HFDetector:
    """Fine-tuned transformer gateway (DeBERTa-v3-base or DistilBERT). Needs requirements-extra.txt and a GPU."""

    def __init__(self, name=None, max_len=256, size=256, stride=128, seed=42, model=None, tok=None, positive_index=1):
        self.name, self.max_len, self.size, self.stride, self.seed = name, max_len, size, stride, seed
        self.model, self.tok, self.positive_index = model, tok, positive_index

    def fit(self, texts, labels, val_texts, val_labels, out_dir, cfg_model, fp16=True):
        import torch
        from datasets import Dataset
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, set_seed)
        set_seed(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.name, num_labels=2)
        enc = lambda X, y: Dataset.from_dict({"text": list(X), "label": list(map(int, y))}).map(
            lambda b: self.tok(b["text"], truncation=True, max_length=self.max_len), batched=True)
        def f1m(pred):
            yhat = pred.predictions.argmax(-1); y = pred.label_ids
            tp = ((y == 1) & (yhat == 1)).sum(); fp_ = ((y == 0) & (yhat == 1)).sum(); fn = ((y == 1) & (yhat == 0)).sum()
            return {"f1": float(2 * tp / max(1, 2 * tp + fp_ + fn))}
        kw = dict(output_dir=str(out_dir), seed=self.seed, num_train_epochs=cfg_model["epochs"], learning_rate=cfg_model["lr"],
                  per_device_train_batch_size=cfg_model["batch"], per_device_eval_batch_size=32,
                  gradient_accumulation_steps=cfg_model["grad_accum"], warmup_ratio=cfg_model["warmup"],
                  weight_decay=cfg_model["weight_decay"], save_strategy="epoch", load_best_model_at_end=True,
                  metric_for_best_model="f1", save_total_limit=1, fp16=bool(fp16 and torch.cuda.is_available()), report_to=[])
        try:
            args = TrainingArguments(eval_strategy="epoch", **kw)
        except TypeError:          # older transformers
            args = TrainingArguments(evaluation_strategy="epoch", **kw)
        Trainer(model=self.model, args=args, train_dataset=enc(texts, labels), eval_dataset=enc(val_texts, val_labels),
                compute_metrics=f1m).train()
        return self

    def _probs(self, batch_texts):
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(dev).eval()
        out = []
        for i in range(0, len(batch_texts), 32):
            enc = self.tok(batch_texts[i:i + 32], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                logits = self.model(**enc).logits.double()
            out.append(torch.softmax(logits, -1)[:, self.positive_index].cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def score(self, texts, mode="trunc"):
        texts = [str(t) for t in texts]
        if any(not t.strip() for t in texts):
            raise ValueError("Empty text passed to the detector. Filter with common.nonempty() first.")
        if mode == "trunc":
            return self._probs(texts)
        out = []
        for t in texts:
            ids = self.tok(t, add_special_tokens=False)["input_ids"]
            chunks = [self.tok.decode(w) for w in windows(ids, self.size - 2, self.stride)]
            out.append(float(self._probs(chunks).max()))
        return np.array(out)

    def save(self, d: Path):
        self.model.save_pretrained(d); self.tok.save_pretrained(d)

    @staticmethod
    def load(d: Path, max_len=256, size=256, stride=128):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        return HFDetector(name=str(d), max_len=max_len, size=size, stride=stride,
                          model=AutoModelForSequenceClassification.from_pretrained(d), tok=AutoTokenizer.from_pretrained(d))


def external(name, max_len, positive_label, size=256, stride=128):
    """Downloaded detector (ProtectAI v2 or Prompt Guard 2), inference only."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    labels = {v.upper(): k for k, v in model.config.id2label.items()}
    idx = labels.get(positive_label.upper(), 1)
    return HFDetector(name=name, max_len=max_len, size=size, stride=stride, model=model, tok=tok, positive_index=idx)
