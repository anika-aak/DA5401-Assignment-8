# DA5401-Assignment-8


## Overview
This notebook explores ensemble learning methods for regression using the **Bike Sharing Demand** dataset.  
The task is to predict the hourly count of rented bikes (`cnt`) based on weather, season, and temporal factors.  
The assignment compares single models and multiple ensemble techniques and discusses their performance.

---

## Dataset
**Source:** [Bike Sharing Dataset – Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset)  
File used: `hour.csv`

The dataset contains hourly observations of bike rentals, weather attributes, and calendar information.

---

## Objectives
1. **Part A — Baseline Models**
   - Implement and evaluate:
     - Linear Regression
     - Decision Tree Regressor (`max_depth = 6`)
   - Compare test RMSE and select the better single model as the baseline.

2. **Part B — Ensemble Methods**
   - **Bagging** using `BaggingRegressor` with a Decision Tree base learner.
   - **Gradient Boosting** using `GradientBoostingRegressor`.
   - Evaluate both models against the baseline.

3. **Part C — Stacking**
   - Combine multiple base models (`KNN`, `Bagging`, and `Gradient Boosting`)
     under a **Ridge meta-learner**.
   - Evaluate and identify the best performing ensemble.

4. **Part D — Analysis**
   - Compare RMSE values across all models.
   - Discuss how each ensemble technique influences bias and variance.
   - Visualize results using:
     - RMSE bar chart
     - Actual vs. Predicted scatter
     - Residual distribution
     - (Optional) Feature importance from Gradient Boosting

5. **Part E — Optimization (optional extension)**
   - Tune hyperparameters for Decision Tree, Bagging, Boosting, and Stacking
     using `GridSearchCV` and cross-validation.
   - Re-evaluate and summarize improvements.

---

## Workflow Summary
1. **Data Access**
   - Download `hour.csv` using Kaggle API or manual upload fallback.
2. **Preprocessing**
   - Drop non-predictive columns: `instant`, `dteday`, `casual`, `registered`.
   - One-Hot Encode categorical variables: `season`, `weathersit`, `mnth`, `hr`.
   - Use a unified `ColumnTransformer` pipeline for all models.
3. **Time-Aware Split**
   - Chronological 80/20 train-test split (to prevent leakage).
4. **Model Training**
   - Train, tune, and evaluate each model.
5. **Evaluation**
   - Metric: Root Mean Squared Error (RMSE)
   - Visualization: Actual vs. Predicted, Residuals, RMSE Comparison.
6. **Interpretation**
   - Analyze model performance in terms of bias–variance trade-off.

---

## Key Results
> *Stacking achieved the lowest RMSE, showing that combining diverse learners through a Ridge meta-model yields superior generalization.*

---

## How to Run in Google Colab
1. Open the `.ipynb` notebook.
2. Upload your `kaggle.json` file for authenticated data download.
3. Execute all cells sequentially.
4. Optional: Enable tuning cells (`Part E`) to optimize performance.

---

---

## Requirements
- Python ≥ 3.10  
- pandas ≥ 2.0  
- scikit-learn ≥ 1.4  
- seaborn / matplotlib for plots  

Install via:
```bash
pip install pandas scikit-learn matplotlib seaborn
```
## Evaluation Metric — Root Mean Squared Error (RMSE)

The Root Mean Squared Error measures the average magnitude of prediction errors:

**Formula:**

RMSE = √( (1 / n) × Σ (ŷᵢ − yᵢ)² )

where:  
- *n* = number of observations  
- *ŷᵢ* = predicted value  
- *yᵢ* = actual (true) value  

**Interpretation:**  
Lower RMSE indicates better predictive accuracy.

## Discussion Summary
Bagging reduces variance but doesn’t fix high bias if base trees are shallow.
Boosting corrects bias by sequential learning, improving over single models.
Stacking integrates linear and nonlinear learners, balancing both bias and variance.
Best performance arises from model diversity rather than depth alone.

Citation: Fanaee-T, Hadi, and Gamper, H. (2014). Bikeshare Data Set. UCI 
Machine Learning Repository. 
○ Download Link (UCI ML Repository): UCI Machine Learning Repository - Bike 
Sharing Dataset https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset
