# Breast Cancer Classification Using Machine Learning

A supervised machine learning project that predicts whether a breast tumour is **malignant or benign** using cell-nuclei measurements. This project demonstrates an end-to-end ML workflow, including exploratory data analysis, preprocessing, model training, cross-validation, hyperparameter tuning, and model evaluation.

> **Disclaimer:** This project is for educational purposes only and is not intended for medical diagnosis or clinical decision-making.

## Problem Statement

Build a binary classification model that identifies whether a tumour is malignant or benign based on numerical features extracted from digitized images of breast masses.

**Target classes:**
- `1` — Malignant
- `0` — Benign

Malignant is treated as the positive class so that recall measures how many actual malignant cases the model identifies.

## Dataset

**Breast Cancer Wisconsin Dataset** from Scikit-learn.

- 569 observations
- 30 numerical features
- 2 target classes
- No external dataset download required

Features include:
- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Symmetry
- Fractal Dimension

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Machine Learning Algorithms

Three classification algorithms are implemented and compared:

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Probability-based classification |
| Decision Tree | Rule-based classification using feature splits |
| Random Forest | Ensemble of decision trees |

## Project Workflow

1. **Data Loading:** Load the Breast Cancer Wisconsin dataset using Scikit-learn.
2. **Exploratory Data Analysis:** Inspect feature distributions, target distribution, missing values, and correlations.
3. **Data Preprocessing:** Prepare features and target labels.
4. **Train-Test Split:** Split the dataset into 80% training and 20% testing using stratification.
5. **Model Training:** Train Logistic Regression, Decision Tree, and Random Forest.
6. **Cross-Validation:** Compare models using 5-fold Stratified K-Fold cross-validation.
7. **Hyperparameter Tuning:** Optimize Random Forest using GridSearchCV.
8. **Model Evaluation:** Evaluate the selected model on the untouched test dataset.
9. **Feature Importance:** Examine the most influential features in the Random Forest model.

## Evaluation Metrics

The following metrics are used:

- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** How many predicted malignant cases are actually malignant.
- **Recall:** How many actual malignant cases are correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Displays true positives, true negatives, false positives, and false negatives.

Recall is prioritized during model selection because missing an actual malignant case is particularly costly in this classification problem.

## Hyperparameter Tuning

Random Forest is optimized using GridSearchCV.

Parameters explored:

- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`

Five-fold cross-validation is used to identify the configuration with the best average recall.

## Key Learnings

- Understanding an end-to-end supervised machine learning workflow.
- Data exploration and preprocessing.
- Feature scaling and classification algorithms.
- Cross-validation and model comparison.
- Hyperparameter optimization using GridSearchCV.
- Evaluation using classification metrics.
- Understanding feature importance and model generalization.
- Preventing data leakage using proper train-test separation and pipelines.

## Project Structure

```text
Breast-Cancer-Classification/
│
├── Ml_Prac_breast_cancer.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Execution

Clone the repository:

```bash
git clone <repository-url>
cd Breast-Cancer-Classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and execute the cells sequentially.

## Future Improvements

- Experiment with additional classification algorithms.
- Perform feature selection and dimensionality reduction.
- Explore threshold optimization.
- Use permutation importance and SHAP for model interpretation.
- Perform more extensive model validation.

## Author

**Akshaya**

GitHub: [Akshaya-06-bit](https://github.com/Akshaya-06-bit)
