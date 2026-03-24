"""
APP STREAMLIT - Congo Sentiment Lab (UI utilisateur simple)

Prérequis:
- Tu as déjà exécuté l'entraînement Option 2, donc tu as:
  backend/models/best_model.json
  backend/models/reports/metrics.json
  + les modèles sauvegardés (tfidf_lr / cnn / lstm / bert)

Cette app:
- Analyse un texte (sentiment + scores)
- Analyse un CSV (colonne text OU Title+Abstract)
- Affiche Evaluation : Macro-F1, MCC, Accuracy + Matrice de confusion (PNG)
- Affiche Comparaison modèles : TF-IDF+LR vs CNN vs LSTM vs BERT

Lancement:
pip install streamlit pandas numpy scikit-learn joblib torch transformers matplotlib
streamlit run app_streamlit.py
"""

import os
import io
import json
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(
    page_title="Congo Sentiment Lab",
    page_icon="📊",
    layout="wide"
)

SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]

# Mets ici le dossier où ton entraînement a sauvegardé les modèles
MODELS_ROOT = os.path.join("backend", "models")

# -----------------------------
# UTILS
# -----------------------------
def clean_text(x: str) -> str:
    x = "" if x is None else str(x)
    x = re.sub(r"\s+", " ", x).strip()
    x = x.replace("\u200b", "")
    return x

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def fig_confusion(cm: np.ndarray, title: str):
    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Real")
    plt.xticks([0,1,2], ["Neg","Neu","Pos"])
    plt.yticks([0,1,2], ["Neg","Neu","Pos"])
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(int(cm[i,j])), ha="center", va="center")
    return fig

# -----------------------------
# MODELS: CNN/LSTM definitions (pour charger les poids torch)
# -----------------------------
class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, num_classes: int = 3, pad_id: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, 128, kernel_size=k, padding=0) for k in (3,4,5)
        ])
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128*3, num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1,2)
        feats = []
        for conv in self.convs:
            c = torch.relu(conv(emb))
            p = torch.max(c, dim=2).values
            feats.append(p)
        h = torch.cat(feats, dim=1)
        h = self.dropout(h)
        return self.fc(h)

class TextLSTM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden: int = 128, num_classes: int = 3, pad_id: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden*2, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        _, (h, _) = self.lstm(emb)
        h_cat = torch.cat([h[0], h[1]], dim=1)
        h_cat = self.dropout(h_cat)
        return self.fc(h_cat)

def encode_simple(text: str, stoi: dict, max_len: int = 200):
    toks = text.lower().split()
    ids = [stoi.get(w, 1) for w in toks][:max_len]
    if len(ids) < max_len:
        ids += [0]*(max_len-len(ids))
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

# -----------------------------
# Inference Router (charge best_model.json)
# -----------------------------
@st.cache_resource
def load_best_model(models_root: str):
    best_path = os.path.join(models_root, "best_model.json")
    if not os.path.exists(best_path):
        raise RuntimeError("best_model.json not found. Please run Option 2 training first.")

    best = load_json(best_path)["best_model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pack = {"best": best, "device": device}

    if best == "tfidf_lr":
        d = os.path.join(models_root, "tfidf_lr")
        pack["vec"] = joblib.load(os.path.join(d, "vectorizer.joblib"))
        pack["clf"] = joblib.load(os.path.join(d, "model.joblib"))

    elif best in ("cnn", "lstm"):
        stoi = joblib.load(os.path.join(models_root, "torch", "vocab.joblib"))
        pack["stoi"] = stoi
        pack["max_len"] = 200

        if best == "cnn":
            m = TextCNN(vocab_size=len(stoi))
            m.load_state_dict(torch.load(os.path.join(models_root, "cnn", "model.pt"), map_location="cpu"))
        else:
            m = TextLSTM(vocab_size=len(stoi))
            m.load_state_dict(torch.load(os.path.join(models_root, "lstm", "model.pt"), map_location="cpu"))

        pack["torch_model"] = m.to(device).eval()

    elif best == "bert":
        d = os.path.join(models_root, "bert")
        pack["tok"] = AutoTokenizer.from_pretrained(d)
        pack["bert"] = AutoModelForSequenceClassification.from_pretrained(d).to(device).eval()

    else:
        raise RuntimeError(f"Unknown Model: {best}")

    return pack

def predict_text(pack: dict, text: str) -> dict:
    text = clean_text(text)
    if len(text) < 5:
        return {"sentiment": "Neutral", "scores": {"Negative": 0.0, "Neutral": 1.0, "Positive": 0.0}, "model": pack["best"]}

    device = pack["device"]
    best = pack["best"]

    if best == "tfidf_lr":
        X = pack["vec"].transform([text])
        proba = pack["clf"].predict_proba(X)[0].tolist()
        idx = int(np.argmax(proba))
        scores = {SENTIMENT_LABELS[i]: float(proba[i]) for i in range(3)}
        return {"sentiment": SENTIMENT_LABELS[idx], "scores": scores, "model": best}

    if best in ("cnn", "lstm"):
        x = encode_simple(text, pack["stoi"], pack["max_len"]).to(device)
        with torch.no_grad():
            logits = pack["torch_model"](x).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy().tolist()
        idx = int(np.argmax(probs))
        scores = {SENTIMENT_LABELS[i]: float(probs[i]) for i in range(3)}
        return {"sentiment": SENTIMENT_LABELS[idx], "scores": scores, "model": best}

    # BERT
    enc = pack["tok"]([text], truncation=True, padding=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        out = pack["bert"](**enc)
        probs = torch.softmax(out.logits.squeeze(0), dim=-1).cpu().numpy().tolist()
    idx = int(np.argmax(probs))
    scores = {SENTIMENT_LABELS[i]: float(probs[i]) for i in range(3)}
    return {"sentiment": SENTIMENT_LABELS[idx], "scores": scores, "model": best}

# -----------------------------
# Sidebar navigation
# -----------------------------
st.sidebar.title("📌 Menu")
page = st.sidebar.radio(
    "Go to :",
    ["Analysis (Text)", "Analysis (CSV)", "Evaluation", "Model Comparison"]
)

# Charger best model (une fois)
pack = load_best_model(MODELS_ROOT)

# Header
st.title("📊 Congo Sentiment Lab")
st.caption("User application — Automatic sentiment analysis (Negative / Neutral / Positive).")

# ==========================================
# PAGE 1 : Analyse texte
# ==========================================
if page == "Analysis (Text)":
    st.subheader("Instant text analysis")

    col1, col2 = st.columns([2, 1], gap="large")

    with col1:
        text = st.text_area(
            "Paste here a scientific message (WhatsApp, LinkedIn, ResearchGate, X) or an abstract :",
            height=180,
            placeholder="Example: We propose a robust method... The results show a significant improvement..."
        )

        run = st.button("Analyze", type="primary", use_container_width=True)

        if run:
            res = predict_text(pack, text)
            st.success(f"Predicted Sentiment: **{res['sentiment']}**  |  Model : **{res['model']}**")

            scores = res["scores"]
            st.write("### Scores (probabilities)")
            st.progress(min(1.0, max(0.0, scores["Positive"])))
            st.caption(f"Positive: {scores['Positive']:.3f} | Neutral: {scores['Neutral']:.3f} | Negative: {scores['Negative']:.3f}")

            st.write("### Details")
            st.json(res)

    with col2:
        st.markdown("#### ℹ️ Informations")
        st.info(
            f"Current best model: **{pack['best']}**\n\n"
            f"- Classes: Negative / Neutral / Positive\n"
            f"- Scores = probabilities\n"
            f"- The models are those trained and saved (Option 2)."
        )

# ==========================================
# PAGE 2 : Analyse CSV
# ==========================================
elif page == "Analysis (CSV)":
    st.subheader("Corpus analysis (CSV)")

    st.markdown(
        "**Expected CSV :**\n"
        "- either a `text` column\n"
        "- or Title and Abstract columns (we build `text = Title + Abstract`)\n\n"
        "Then, we predict the sentiment for each row and display the distributions."
    )

    file = st.file_uploader("Upload your CSV", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)

        # Construire text
        if "text" in df.columns:
            df["text"] = df["text"].astype(str).apply(clean_text)
        elif "Title" in df.columns and "Abstract" in df.columns:
            df["text"] = (df["Title"].fillna("").astype(str) + " " + df["Abstract"].fillna("").astype(str)).apply(clean_text)
        elif "Abstract" in df.columns:
            df["text"] = df["Abstract"].fillna("").astype(str).apply(clean_text)
        elif "Title" in df.columns:
            df["text"] = df["Title"].fillna("").astype(str).apply(clean_text)
        else:
            st.error("Your CSV must contain text or Title/Abstract.")
            st.stop()

        # Prédire
        preds = []
        for t in df["text"].tolist():
            r = predict_text(pack, t)
            preds.append(r["sentiment"])

        df["sentiment"] = preds

        st.success(f"Analysis completed: {len(df)} rows")
        st.dataframe(df.head(20), use_container_width=True)

        # Distribution sentiments
        counts = df["sentiment"].value_counts().to_dict()
        st.write("### Sentiments Distribution")
        st.bar_chart(pd.Series(counts))

        # Si Year existe : évolution temporelle
        if "Year" in df.columns:
            st.write("### Temporal evolution (average score)")
            score_map = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}
            df["sent_score"] = df["sentiment"].map(score_map).fillna(0.0)
            g = df.groupby("Year")["sent_score"].mean().reset_index()
            g = g.sort_values("Year")
            st.line_chart(g.set_index("Year"))

        # Download CSV enrichi
        out_csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download the CSV with the sentiment column.",
            data=out_csv,
            file_name="corpus_with_sentiment.csv",
            mime="text/csv",
            use_container_width=True
        )

# ==========================================
# PAGE 3 : Évaluation (best model)
# ==========================================
elif page == "Evaluation":
    st.subheader("Evaluation of the best model")

    best_json_path = os.path.join(MODELS_ROOT, "best_model.json")
    metrics_path = os.path.join(MODELS_ROOT, "reports", "metrics.json")
    confusion_best_png = os.path.join(MODELS_ROOT, "reports", "confusion_best.png")

    if not os.path.exists(best_json_path) or not os.path.exists(metrics_path):
        st.error("Evaluation files are missing. Run training with Option 2 first.")
        st.stop()

    best_info = load_json(best_json_path)
    all_metrics = load_json(metrics_path)

    best_name = best_info["best_model"]
    met = all_metrics[best_name]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", best_name)
    c2.metric("Macro-F1", f"{met['macro_f1']:.4f}")
    c3.metric("MCC", f"{met['mcc']:.4f}")
    c4.metric("Accuracy", f"{met['accuracy']:.4f}")

    st.write("### Confusion Matrix (PNG 300 dpi)")
    if os.path.exists(confusion_best_png):
        st.image(confusion_best_png, use_container_width=True)
        with open(confusion_best_png, "rb") as f:
            st.download_button(
                "Download confusion_best.png",
                data=f,
                file_name="confusion_best.png",
                mime="image/png",
                use_container_width=True
            )
    else:
        cm = np.array(met["confusion_matrix"], dtype=int)
        fig = fig_confusion(cm, f"Confusion Matrix - BEST ({best_name})")
        st.pyplot(fig, use_container_width=True)

    st.write("### Detailed report (classification report)")
    st.json(met["report"])

# ==========================================
# PAGE 4 : Comparaison modèles
# ==========================================
else:
    st.subheader("Model comparison (TF-IDF + LR vs CNN vs LSTM vs BERT)")

    metrics_path = os.path.join(MODELS_ROOT, "reports", "metrics.json")
    if not os.path.exists(metrics_path):
        st.error("metrics.json not found. Run training with Option 2 first.")
        st.stop()

    all_metrics = load_json(metrics_path)

    rows = []
    for name, met in all_metrics.items():
        rows.append({
            "model": name,
            "macro_f1": met["macro_f1"],
            "mcc": met["mcc"],
            "accuracy": met["accuracy"]
        })

    comp = pd.DataFrame(rows).sort_values(["macro_f1", "mcc"], ascending=False)
    st.dataframe(comp, use_container_width=True)

    st.write("### Graphique (Macro-F1)")
    st.bar_chart(comp.set_index("model")["macro_f1"])

    st.write("### Graphique (MCC)")
    st.bar_chart(comp.set_index("model")["mcc"])

    st.caption("The best_model is selected according to Macro-F1 then MCC.")
