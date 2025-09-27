# 🌸 Iris Classification — Mini Project

A clean, beginner-friendly machine learning project based on the classic **Iris dataset**.  

This repo demonstrates:
- 📊 Data loading & quick EDA  
- 🤖 Training multiple models (Logistic Regression, SVM, Decision Tree)  
- 📈 Comparing accuracy & visualizing results  
- 💾 Saving metrics, plots, and the best model  

> Created on 2025-09-27  

---

## 📂 Project Structure

```
iris-ml-starter/
├── notebooks/
│   └── iris_classification.ipynb   # Main notebook
├── src/
│   └── train.py                    # Training script (saves metrics & plots)
├── results/                        # Stores metrics.json + confusion_matrix.png
├── .gitignore
├── requirements.txt
├── README.md
└── iris_classification.html         # Exported notebook for easy viewing
```

---

## 🚀 Quickstart

```bash
# 1) Create & activate a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Option A: Run the training script
python src/train.py

# 4) Option B: Open the notebook
jupyter lab   # or: jupyter notebook
```

---

## 🧪 What it does

- Trains **three models**: Logistic Regression, SVM (RBF), Decision Tree  
- Uses cross-validation for robust training metrics  
- Evaluates on a held-out test set  
- Saves outputs to `results/`:
  - `metrics.json` → cross-validation & test scores
  - `confusion_matrix.png` → visual confusion matrix  
- Saves the **best model** to `models/best_model.joblib`  

You can also view the exported notebook → [`iris_classification.html`](./iris_classification.html)  
(directly in your browser without running any code).

---

## 📈 Results Preview

Here’s an example confusion matrix from one run of the notebook:  

![Confusion Matrix](results/confusion_matrix.png)

Typical test accuracy: **~0.97 with SVM**  
*(exact numbers vary slightly depending on random split & environment)*

---

## 📝 Tips for GitHub

- ✨ Add a repo description:  
  *“Starter ML: Iris classification with Logistic Regression, SVM, and Decision Tree.”*  
- 📌 Pin this repo on your profile so it shows up at the top.  
- 🔮 Extend it in future:
  - Try **k-NN**, **Random Forest**, or hyperparameter tuning (`GridSearchCV`).  
  - Deploy a tiny **Streamlit app** to demo predictions interactively.  
  - Explore **Explainable AI** methods (e.g., SHAP, LIME) as a natural next step.  

---

## 🛡️ License

**MIT License** — free to use, learn from, and modify.
