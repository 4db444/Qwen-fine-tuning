# Fine-Tuning Qwen2.5-1.5B-Instruct (LoRA / SFT)

Projet de fine-tuning du modèle `Qwen/Qwen2.5-1.5B-Instruct` sur le dataset
`bitext/Bitext-customer-support-llm-chatbot-training-dataset` avec **LoRA (PEFT)** et
**TRL SFTTrainer**.

## Structure

```
fine-tuning/
├── pyproject.toml
├── .env.example
├── data/
│   ├── raw/
│   └── processed/              # cleaned_dataset (HF Dataset saved to disk)
├── notebooks/
│   ├── exploration.ipynb      # Étape 1: chargement, analyse, nettoyage
│   └── training.ipynb         # Étapes 2-3: formatage, LoRA, SFT, évaluation
├── src/
│   ├── config.py              # chemins + hyperparamètres (source unique)
│   ├── data/                  # load / explore / preprocess / save
│   ├── preparation/           # split 80/10/10, chat template, tokenisation
│   ├── train/                 # LoRA config, SFTTrainer, évaluation
│   └── visualization/         # bar plots, histogrammes
├── models/                    # checkpoints + adaptateurs LoRA
├── reports/
│   ├── tables/                # pre-cleaning / post-cleaning / models
│   └── figures/
└── app/
    └── streamlit_app.py       # démo inference (modèle + adaptateurs)
```

## Étapes couvertes

### Étape 1 — Exploration des données et preprocessing NLP
- Chargement du dataset via Hugging Face `datasets`.
- Analyse: catégories, intentions, distribution, longueurs, doublons, valeurs manquantes.
- Nettoyage/normalisation textuelle (espaces, lignes vides, doublons).
- Split **Train / Validation / Test = 80 / 10 / 10** (seedé).
- Formatage des conversations avec le **Chat Template** du tokenizer Qwen.

### Étape 2 — Transformers et préparation du LLM
- Chargement de `Qwen/Qwen2.5-1.5B-Instruct` avec `transformers`.
- Test du modèle initial (génération avant fine-tuning) dans le notebook.

### Étape 3 — Fine-Tuning avec LoRA
- Configuration PEFT LoRA (`r`, `alpha`, `dropout`, `target_modules`).
- Supervised Fine-Tuning avec `trl.SFTTrainer`.
- Entraînement sur **10 epochs** (configurable dans `src/config.py`).
- Suivi des `train_loss` / `eval_loss`, sauvegarde des adaptateurs.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env  # puis ajuster RANDOM_SEED si besoin
```

## Utilisation

1. Lancer l'exploration/nettoyage :
   - ouvrir `notebooks/exploration.ipynb` et exécuter les cellules dans l'ordre.
2. Lancer le fine-tuning :
   - ouvrir `notebooks/training.ipynb` et exécuter les cellules dans l'ordre.
   - pour un smoke test rapide (sans entraînement complet), décommenter `max_steps=2`.
3. Lancer la démo :
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Notes
- La seed est centralisée dans `.env` (`RANDOM_SEED`).
- Les hyperparamètres LoRA/SFT sont centralisés dans `src/config.py`.
- Les notebooks orchestrent; la logique réutilisable est dans `src/`.
- Le dataset et les poids du modèle sont téléchargés par Hugging Face au premier run.
