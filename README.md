# 🌸 CodeAlpha_IrisFlowerClassification (Pro Edition)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)
![Status](https://img.shields.io/badge/status-complete-brightgreen)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-100%25-success)

**CodeAlpha Data Science Internship — Task 1**

An end-to-end, production-style machine learning pipeline for classifying
Iris flowers — built to go beyond a basic classroom exercise.

## 🎯 Objective
Classify Iris flowers into *Setosa*, *Versicolor*, or *Virginica* using
sepal/petal measurements, with a rigorous, deployable ML pipeline.

## ✨ What Makes This Different
Most submissions stop at "train one model, print accuracy." This project adds:

| Feature | Why it matters |
|---|---|
| 🔍 **Hyperparameter tuning (GridSearchCV)** | Every model is tuned, not just run with defaults |
| 🗳 **Voting Ensemble** | Combines top 3 tuned models for a more robust prediction |
| 📊 **Stratified 5-fold CV** | Reports mean ± std, not a single lucky train/test split |
| 📈 **Multiclass ROC-AUC curves** | Shows per-class discrimination, not just accuracy |
| 📉 **Learning curves** | Diagnoses over/underfitting — proves the model generalizes |
| 🧩 **Permutation feature importance** | Model-agnostic, more honest than built-in importances |
| 🗺 **Decision boundary plot** | Visualizes exactly how the model separates species |
| 🌐 **PCA 2D & 3D projections** | Shows class separability in reduced dimensions |
| 💾 **Saved, deployable model** | `best_iris_model.joblib` + a `predict_species()` function |
| 🎛 **Interactive prediction widget** | Live sliders for demoing in Colab / video |

## 📊 Dataset
Classic Iris dataset (150 samples, 3 balanced classes) via `sklearn.datasets`.

## 🏆 Results

**Best Model: Logistic Regression (tuned, C=10)** — **100% test accuracy**

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| **Logistic Regression** | 0.9667 | **1.0000** |
| Decision Tree | 0.9583 | 0.9667 |
| Random Forest | 0.9583 | 0.9667 |
| Voting Ensemble | 0.9583 | 0.9667 |
| K-Nearest Neighbors | 0.9667 | 0.9333 |
| Support Vector Machine | 0.9750 | 0.9333 |

**Most important features:** Petal Width (27%) and Petal Length (26.5%) —
sepal measurements matter far less.

## 📁 Project Structure
```
CodeAlpha_IrisFlowerClassification/
├── iris_classification_pro.py     # Main pipeline
├── colab_interactive_widget.py    # Optional: interactive demo cell for Colab
├── requirements.txt
├── README.md
├── best_iris_model.joblib         # Saved trained model
├── scaler.joblib                  # Saved feature scaler
└── outputs/
    ├── pairplot.png
    ├── violin_plots.png
    ├── correlation_heatmap.png
    ├── pca_2d.png
    ├── pca_3d.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    ├── roc_curves.png
    ├── learning_curve.png
    ├── feature_importance.png
    ├── decision_boundary.png
    └── tuning_results.csv
```

## ▶️ How to Run

### Option A — Google Colab (recommended, zero setup)
1. Open [colab.research.google.com](https://colab.research.google.com), new notebook.
2. Paste the contents of `iris_classification_pro.py` into a cell, run it.
3. (Optional demo) Paste `colab_interactive_widget.py` into a new cell and run
   it for a live interactive prediction slider.

### Option B — Local
```bash
pip install -r requirements.txt
python iris_classification_pro.py
```

## 🔮 Using the Saved Model
```python
import joblib
import numpy as np

model = joblib.load("best_iris_model.joblib")
scaler = joblib.load("scaler.joblib")

sample = np.array([[5.1, 3.5, 1.4, 0.2]])   # sepal_len, sepal_wid, petal_len, petal_wid
sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)
print(prediction)   # -> 0 (setosa)
```

## 📌 Key Insights
- Petal measurements are dramatically more discriminative than sepal
  measurements — confirmed independently by both built-in and permutation
  importance methods.
- Setosa is linearly separable from the other two species; almost all
  model confusion happens between Versicolor and Virginica, visible clearly
  in the decision boundary plot.
- Simple, well-tuned linear models (Logistic Regression) match or beat more
  complex models here — a good reminder that model complexity isn't always
  the answer.
- The learning curve shows training and validation scores converge closely,
  indicating the model is neither over- nor under-fitting.

## 📄 License
This project is licensed under the **GNU General Public License v3.0** — see the [LICENSE](LICENSE) file for details.

---
*Part of the CodeAlpha Data Science Internship.*
