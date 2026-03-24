# Congo Sentiment Lab — Application (Entraînement complet + UI Streamlit)

Cette application permet d’analyser automatiquement le **sentiment** dans des communications scientifiques (messages, abstracts, posts professionnels) en **3 classes** :

- **Négatif**
- **Neutre**
- **Positif**

Le projet suit le chapitre méthodologique :

**Dataset → Prétraitement → Construction du corpus → Weak labeling (Car les donnees n'ont pas de label) → Entraînement (TF-IDF+LR / CNN / LSTM / BERT) → Évaluation (macro-F1, MCC, matrice de confusion) → Sauvegarde du meilleur modèle → Application utilisateur (Streamlit).**

---

## 1) Prérequis

### 1.1. Python
- Python **3.10+** recommandé.

### 1.2. Librairies à installer
Dans ton environnement virtuel (`venv`) :

```bash
pip install pandas numpy scikit-learn joblib matplotlib
pip install torch transformers
pip install vaderSentiment langdetect
pip install streamlit