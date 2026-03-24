"""
OPTION 2 (WEAK SUPERVISION) + ENTRAINEMENT COMPLET + EVALUATION + SAUVEGARDE (FICHIER UNIQUE)

Ce script fait TOUT, dans l'ordre :
1) Charge un CSV (avec Title/Abstract OU text)
2) Construit la colonne text si besoin (Title + Abstract)
3) Weak-labeling (pré-étiquetage) -> label + score de confiance
4) Filtre les exemples haute confiance -> dataset supervisé (text, label)
5) Entraîne 4 modèles : TF-IDF+LogReg, CNN, LSTM, BERT(SciBERT)
6) Évalue chaque modèle : Accuracy, Macro-F1, MCC, Matrice de confusion
7) Sauvegarde tous les modèles + rapports + sélection du meilleur modèle (macro-F1 puis MCC)
8) Génère les figures PNG (300 dpi) des matrices de confusion.

USAGE (exemples) :
- Publications (Title/Abstract) :
  python model_training.py --input Mystere_Data_congo_research_multi.csv --out backend/models --conf 0.65

- Déjà un fichier avec colonne text :
  python model_training.py --input messages.csv --text_col text --out backend/models

PARAMETRES IMPORTANTS :
- --conf 0.75  : seuil confiance (plus haut = labels plus propres mais moins nombreux)
- --bert_epochs 2  : epochs BERT (augmente si tu as + de données)
- --torch_epochs 5 : epochs CNN/LSTM
"""

import os
import re
import json
import math
import random
import joblib
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    accuracy_score,
    classification_report
)

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# =========================================================
# 0) Reproductibilité (important pour la rigueur scientifique)
# =========================================================
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ==========================================
# 1) Prétraitement minimal (BERT-friendly)
# ==========================================
def clean_text(x: str) -> str:
    x = "" if x is None else str(x)
    x = re.sub(r"\s+", " ", x).strip()
    x = x.replace("\u200b", "")  # enlève zero-width space si présent
    return x

# ==========================================
# 2) Weak supervision (Option 2)
#    - Mix VADER(EN) + règles FR + emojis + ponctuation
# ==========================================
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except Exception:
    raise RuntimeError("Installe vaderSentiment: pip install vaderSentiment")

try:
    from langdetect import detect
except Exception:
    raise RuntimeError("Installe langdetect: pip install langdetect")

SENTIMENT_LABELS = {0: "negatif", 1: "neutre", 2: "positif"}

# Petit lexique FRANCAIS (On peut enrichir selon le domaine)
FR_POS = {
    "important", "innovant", "efficace", "améliore", "ameliorer", "robuste", "fiable",
    "prometteur", "performant", "succès", "succes", "excellent", "pertinent", "valide",
    "optimal", "optimise", "optimisé", "satisfaisant", "encourageant", "significatif"
}
FR_NEG = {
    "limite", "limitation", "faible", "erreur", "inadéquat", "probleme", "problème",
    "difficile", "complexe", "insuffisant", "incertain", "biais", "risque",
    "défaillance", "defaillance", "instable", "incohérent", "incoherent"
}

POS_EMOJI = {"✅", "😊", "🙂", "👍", "🎉", "✨", "💡"}
NEG_EMOJI = {"❌", "😟", "😞", "👎", "💔", "⚠️", "😠"}

analyzer = SentimentIntensityAnalyzer()

def detect_lang_safe(text: str) -> str:
    try:
        return detect(text) if len(text) > 20 else "unknown"
    except Exception:
        return "unknown"

def count_hits(text: str, vocab: set) -> int:
    words = re.findall(r"[A-Za-zÀ-ÿ']+", text.lower())
    return sum(1 for w in words if w in vocab)

def emoji_score(text: str) -> float:
    score = 0.0
    for e in POS_EMOJI:
        if e in text:
            score += 0.5
    for e in NEG_EMOJI:
        if e in text:
            score -= 0.5
    return score

def punct_intensity(text: str) -> float:
    ex = text.count("!")
    qu = text.count("?")
    dots = text.count("...")
    return min(1.0, 0.08 * (ex + qu + 2 * dots))

def weak_label(text: str) -> Tuple[int, float, Dict]:
    """
    Retour:
      label_id (0/1/2), confidence (0..1), debug dict
    """
    t = clean_text(text)
    lang = detect_lang_safe(t)

    vader_compound = analyzer.polarity_scores(t)["compound"]  # [-1..1]
    pos_hits = count_hits(t, FR_POS)
    neg_hits = count_hits(t, FR_NEG)

    # Score FR approx dans [-1..1]
    fr_raw = (pos_hits - neg_hits) / max(1, (pos_hits + neg_hits))

    em = emoji_score(t)                  # signaux paralinguistiques
    inten = punct_intensity(t)           # intensité émotionnelle approximative

    # Fusion (si texte EN, VADER a plus de poids)
    if lang.startswith("en"):
        score = 0.75 * vader_compound + 0.15 * fr_raw + 0.10 * em
    else:
        score = 0.25 * vader_compound + 0.65 * fr_raw + 0.10 * em

    confidence = min(1.0, abs(score) + 0.35 * inten)

    # Seuils de polarité (adaptables)
    if score >= 0.20:
        label = 2
    elif score <= -0.20:
        label = 0
    else:
        label = 1

    debug = {
        "lang": lang,
        "vader": float(vader_compound),
        "fr_raw": float(fr_raw),
        "pos_hits": int(pos_hits),
        "neg_hits": int(neg_hits),
        "emoji": float(em),
        "intensity": float(inten),
        "score": float(score),
        "confidence": float(confidence),
    }
    return label, confidence, debug

# ==========================================
# 3) Métriques (Evaluation)
# ==========================================
def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict:
    # Forcer l'évaluation sur 3 classes même si une classe est absente dans y_true/y_pred
    labels = [0, 1, 2]
    target_names = ["Negatif", "Neutre", "Positif"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    macro_f1 = f1_score(
        y_true, y_pred,
        average="macro",
        labels=labels,
        zero_division=0
    )

    mcc = matthews_corrcoef(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "mcc": float(mcc),
        "confusion_matrix": cm.tolist(),
        "report": report
    }

def save_confusion_png(cm: np.ndarray, title: str, out_path: str) -> None:
    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.xticks([0, 1, 2], ["Neg", "Neu", "Pos"])
    plt.yticks([0, 1, 2], ["Neg", "Neu", "Pos"])
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(int(cm[i, j])), ha="center", va="center")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ==========================================
# 4) Modèles Torch : CNN & LSTM
# ==========================================
class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, num_classes: int = 3, pad_id: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, 128, kernel_size=k, padding=0) for k in (3, 4, 5)
        ])
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128 * 3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)  # [B, E, T]
        feats = []
        for conv in self.convs:
            c = torch.relu(conv(emb))           # [B, C, T-k+1]
            p = torch.max(c, dim=2).values      # [B, C]
            feats.append(p)
        h = torch.cat(feats, dim=1)             # [B, 3C]
        h = self.dropout(h)
        return self.fc(h)

class TextLSTM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden: int = 128, num_classes: int = 3, pad_id: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)                # [B, T, E]
        _, (h, _) = self.lstm(emb)             # h: [2, B, H]
        h_cat = torch.cat([h[0], h[1]], dim=1) # [B, 2H]
        h_cat = self.dropout(h_cat)
        return self.fc(h_cat)

# ==========================================
# 5) Tokenizer simple CNN/LSTM (word-level)
# ==========================================
def build_vocab(texts: List[str], max_vocab: int = 30000) -> Dict[str, int]:
    from collections import Counter
    counter = Counter()
    for t in texts:
        for w in t.lower().split():
            counter[w] += 1

    most = counter.most_common(max_vocab - 2)
    stoi = {"<pad>": 0, "<unk>": 1}
    for i, (w, _) in enumerate(most, start=2):
        stoi[w] = i
    return stoi

def encode_text(text: str, stoi: Dict[str, int], max_len: int = 200) -> List[int]:
    toks = text.lower().split()
    ids = [stoi.get(w, 1) for w in toks][:max_len]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    return ids

class TorchTextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], stoi: Dict[str, int], max_len: int = 200):
        self.x = [encode_text(t, stoi, max_len) for t in texts]
        self.y = labels

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.x[idx], dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.long)
        )

def train_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    epochs: int = 5,
    lr: float = 1e-3
) -> nn.Module:
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_macro_f1 = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        # Validation macro-F1
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                pred = torch.argmax(logits, dim=1).cpu().numpy().tolist()
                ps += pred
                ys += yb.numpy().tolist()

        met = compute_metrics(ys, ps)
        if met["macro_f1"] > best_macro_f1:
            best_macro_f1 = met["macro_f1"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

# ==========================================
# 6) Fine-tuning BERT (SciBERT)
# ==========================================
def train_bert(
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    out_dir: str,
    backbone: str,
    epochs: int,
    lr: float,
    batch_size: int
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSequenceClassification.from_pretrained(backbone, num_labels=3).to(device)

    def make_loader(texts, labels, shuffle: bool):
        enc = tokenizer(texts, truncation=True, padding=True, max_length=256, return_tensors="pt")
        ds = torch.utils.data.TensorDataset(
            enc["input_ids"],
            enc["attention_mask"],
            torch.tensor(labels, dtype=torch.long)
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    tr_loader = make_loader(train_texts, train_labels, shuffle=True)
    va_loader = make_loader(val_texts, val_labels, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = epochs * len(tr_loader)
    sched = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=max(10, total_steps // 10),
        num_training_steps=total_steps
    )
    loss_fn = nn.CrossEntropyLoss()

    best_macro_f1 = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        for ids, attn, y in tr_loader:
            ids, attn, y = ids.to(device), attn.to(device), y.to(device)
            opt.zero_grad()
            out = model(input_ids=ids, attention_mask=attn)
            loss = loss_fn(out.logits, y)
            loss.backward()
            opt.step()
            sched.step()

        # Validation macro-F1
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for ids, attn, y in va_loader:
                ids, attn = ids.to(device), attn.to(device)
                out = model(input_ids=ids, attention_mask=attn)
                pred = torch.argmax(out.logits, dim=1).cpu().numpy().tolist()
                ps += pred
                ys += y.numpy().tolist()

        met = compute_metrics(ys, ps)
        if met["macro_f1"] > best_macro_f1:
            best_macro_f1 = met["macro_f1"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    return model, tokenizer

# ==========================================
# 7) Pipeline complet (Option 2 -> Training)
# ==========================================
def build_text_column(df: pd.DataFrame, text_col: Optional[str]) -> pd.Series:
    # Si l'utilisateur précise une colonne texte, on la prend.
    if text_col is not None:
        if text_col not in df.columns:
            raise ValueError(f"--text_col '{text_col}' introuvable dans le CSV.")
        return df[text_col].fillna("").astype(str).apply(clean_text)

    # Sinon on tente Title+Abstract (publications)
    if "Title" in df.columns and "Abstract" in df.columns:
        return (df["Title"].fillna("").astype(str) + " " + df["Abstract"].fillna("").astype(str)).apply(clean_text)

    # Sinon, on tente Abstract seul
    if "Abstract" in df.columns:
        return df["Abstract"].fillna("").astype(str).apply(clean_text)

    # Sinon, Title seul
    if "Title" in df.columns:
        return df["Title"].fillna("").astype(str).apply(clean_text)

    raise ValueError("Impossible de construire 'text'. Fournis --text_col, ou Title/Abstract.")

def run_weak_labeling(texts: List[str]) -> pd.DataFrame:
    rows = []
    for t in texts:
        y, conf, dbg = weak_label(t)
        rows.append({
            "text": t,
            "label_id": int(y),
            "label": SENTIMENT_LABELS[int(y)],
            "confidence": float(conf),
            **dbg
        })
    return pd.DataFrame(rows)

def main(args):
    seed_everything(args.seed)

    os.makedirs(args.out, exist_ok=True)

    # -----------------------------
    # A) Charger CSV brut
    # -----------------------------
    raw_df = pd.read_csv(args.input)
    text_series = build_text_column(raw_df, args.text_col)
    texts = text_series.tolist()

    # -----------------------------
    # B) Weak labeling
    # -----------------------------
    weak_df = run_weak_labeling(texts)

    # Sauvegarde complète (audit scientifique)
    weak_all_path = os.path.join(args.out, "weak_labeled_all.csv")
    weak_df.to_csv(weak_all_path, index=False, encoding="utf-8")

    # Filtrer high-confidence
    high_df = weak_df[weak_df["confidence"] >= args.conf].copy()
    print("\n=== Label distribution après filtrage (high-confidence) ===")
    print(high_df["label"].value_counts(dropna=False))

    # Sécurité : si trop petit, on avertit clairement
    if len(high_df) < 200:
        raise RuntimeError(
            f"Trop peu d'exemples haute confiance (n={len(high_df)}). "
            f"Baisse --conf (ex: 0.65) ou enrichis tes données."
        )

    # Dataset supervisé final
    labeled_path = os.path.join(args.out, "labeled_messages.csv")
    high_df[["text", "label"]].to_csv(labeled_path, index=False, encoding="utf-8")

    # Convertir label -> int pour training
    label_to_id = {"negatif": 0, "neutre": 1, "positif": 2}
    y_all = [label_to_id[x] for x in high_df["label"].tolist()]
    X_all = high_df["text"].tolist()

    # -----------------------------
    # C) Split train/val/test
    # -----------------------------
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X_all, y_all, test_size=0.30, random_state=args.seed, stratify=y_all
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=args.seed, stratify=y_tmp
    )

    results = {}

    reports_dir = os.path.join(args.out, "reports")
    conf_dir = os.path.join(reports_dir, "confusion_all")
    os.makedirs(conf_dir, exist_ok=True)

    # ==================================================
    # 1) TF-IDF + Logistic Regression
    # ==================================================
    tfidf_dir = os.path.join(args.out, "tfidf_lr")
    os.makedirs(tfidf_dir, exist_ok=True)

    vectorizer = TfidfVectorizer(max_features=60000, ngram_range=(1, 2))
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=2000, n_jobs=-1)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte).tolist()

    met = compute_metrics(y_test, pred)
    results["tfidf_lr"] = met

    # Sauvegarder modèle TF-IDF+LR
    joblib.dump(vectorizer, os.path.join(tfidf_dir, "vectorizer.joblib"))
    joblib.dump(clf, os.path.join(tfidf_dir, "model.joblib"))

    # PNG confusion
    cm = np.array(met["confusion_matrix"], dtype=int)
    save_confusion_png(cm, "Confusion Matrix - TFIDF+LR", os.path.join(conf_dir, "tfidf_lr.png"))

    # ==================================================
    # 2) CNN / LSTM (PyTorch)
    # ==================================================
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Vocab
    stoi = build_vocab(X_train, max_vocab=30000)
    torch_shared_dir = os.path.join(args.out, "torch")
    os.makedirs(torch_shared_dir, exist_ok=True)
    joblib.dump(stoi, os.path.join(torch_shared_dir, "vocab.joblib"))

    tr_ds = TorchTextDataset(X_train, y_train, stoi, max_len=args.max_len)
    va_ds = TorchTextDataset(X_val, y_val, stoi, max_len=args.max_len)
    te_ds = TorchTextDataset(X_test, y_test, stoi, max_len=args.max_len)

    tr_loader = DataLoader(tr_ds, batch_size=args.torch_bs, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=args.torch_bs * 2, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=args.torch_bs * 2, shuffle=False)

    # ---- CNN
    cnn_dir = os.path.join(args.out, "cnn")
    os.makedirs(cnn_dir, exist_ok=True)
    cnn = TextCNN(vocab_size=len(stoi)).to(device)
    cnn = train_torch_model(
        cnn, tr_loader, va_loader, device,
        epochs=args.torch_epochs, lr=args.torch_lr
    )
    cnn.eval()

    ps = []
    with torch.no_grad():
        for xb, yb in te_loader:
            xb = xb.to(device)
            logits = cnn(xb)
            ps += torch.argmax(logits, dim=1).cpu().numpy().tolist()

    met = compute_metrics(y_test, ps)
    results["cnn"] = met
    torch.save(cnn.state_dict(), os.path.join(cnn_dir, "model.pt"))

    cm = np.array(met["confusion_matrix"], dtype=int)
    save_confusion_png(cm, "Confusion Matrix - CNN", os.path.join(conf_dir, "cnn.png"))

    # ---- LSTM
    lstm_dir = os.path.join(args.out, "lstm")
    os.makedirs(lstm_dir, exist_ok=True)
    lstm = TextLSTM(vocab_size=len(stoi)).to(device)
    lstm = train_torch_model(
        lstm, tr_loader, va_loader, device,
        epochs=args.torch_epochs, lr=args.torch_lr
    )
    lstm.eval()

    ps = []
    with torch.no_grad():
        for xb, yb in te_loader:
            xb = xb.to(device)
            logits = lstm(xb)
            ps += torch.argmax(logits, dim=1).cpu().numpy().tolist()

    met = compute_metrics(y_test, ps)
    results["lstm"] = met
    torch.save(lstm.state_dict(), os.path.join(lstm_dir, "model.pt"))

    cm = np.array(met["confusion_matrix"], dtype=int)
    save_confusion_png(cm, "Confusion Matrix - LSTM", os.path.join(conf_dir, "lstm.png"))

    # ==================================================
    # 3) BERT (SciBERT)
    # ==================================================
    bert_dir = os.path.join(args.out, "bert")
    backbone = args.backbone

    bert_model, bert_tok = train_bert(
        X_train, y_train, X_val, y_val,
        out_dir=bert_dir,
        backbone=backbone,
        epochs=args.bert_epochs,
        lr=args.bert_lr,
        batch_size=args.bert_bs
    )

    # Test BERT
    bert_model.eval()
    enc = bert_tok(X_test, truncation=True, padding=True, max_length=256, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    att = enc["attention_mask"].to(device)

    with torch.no_grad():
        out = bert_model(input_ids=ids, attention_mask=att)
        pred = torch.argmax(out.logits, dim=1).cpu().numpy().tolist()

    met = compute_metrics(y_test, pred)
    results["bert"] = met

    cm = np.array(met["confusion_matrix"], dtype=int)
    save_confusion_png(cm, "Confusion Matrix - BERT (SciBERT)", os.path.join(conf_dir, "bert.png"))

    # ==================================================
    # D) Choisir meilleur modèle (macro-F1 puis MCC)
    # ==================================================
    best_name = None
    best_key = (-1.0, -1.0)
    for name, met in results.items():
        key = (met["macro_f1"], met["mcc"])
        if key > best_key:
            best_key = key
            best_name = name

    # ==================================================
    # E) Sauvegarder rapports
    # ==================================================
    metrics_path = os.path.join(reports_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    best_path = os.path.join(args.out, "best_model.json")
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(
            {"best_model": best_name, "criteria": {"macro_f1": best_key[0], "mcc": best_key[1]}},
            f, ensure_ascii=False, indent=2
        )

    # PNG confusion du meilleur modèle (copie)
    best_cm = np.array(results[best_name]["confusion_matrix"], dtype=int)
    best_png = os.path.join(reports_dir, "confusion_best.png")
    save_confusion_png(best_cm, f"Confusion Matrix - BEST ({best_name})", best_png)

    # Résumé console (utile)
    print("\n✅ FINI.")
    print("Fichiers importants :")
    print(" - Weak labels (audit)  :", weak_all_path)
    print(" - Labeled (train)      :", labeled_path)
    print(" - Metrics JSON         :", metrics_path)
    print(" - Best model JSON      :", best_path)
    print(" - Confusion BEST PNG   :", best_png)
    print("\n🏆 Best model =", best_name, "| macro_f1 =", best_key[0], "| mcc =", best_key[1])
    print("Dataset high-confidence :", len(high_df), " (seuil conf >=", args.conf, ")")

# ==========================================
# 8) CLI
# ==========================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV brut (Title/Abstract ou text)")
    ap.add_argument("--out", required=True, help="Dossier sortie (ex: backend/models)")
    ap.add_argument("--text_col", default=None, help="Nom de colonne texte si déjà présent (sinon Title+Abstract)")
    ap.add_argument("--conf", type=float, default=0.75, help="Seuil confiance pour garder les labels (0..1)")
    ap.add_argument("--seed", type=int, default=42, help="Seed reproductibilité")

    # Torch (CNN/LSTM)
    ap.add_argument("--max_len", type=int, default=200, help="Longueur max token word-level (CNN/LSTM)")
    ap.add_argument("--torch_epochs", type=int, default=5, help="Epochs pour CNN/LSTM")
    ap.add_argument("--torch_lr", type=float, default=1e-3, help="LR pour CNN/LSTM")
    ap.add_argument("--torch_bs", type=int, default=32, help="Batch size CNN/LSTM")

    # BERT
    ap.add_argument("--backbone", default="allenai/scibert_scivocab_uncased", help="Backbone BERT")
    ap.add_argument("--bert_epochs", type=int, default=2, help="Epochs BERT")
    ap.add_argument("--bert_lr", type=float, default=2e-5, help="LR BERT")
    ap.add_argument("--bert_bs", type=int, default=8, help="Batch size BERT")

    args = ap.parse_args()
    main(args)