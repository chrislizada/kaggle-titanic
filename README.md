# Titanic Survival Prediction - CatBoost Classifier

A machine learning solution for the Kaggle Titanic competition using CatBoost with Bayesian optimization.

## Results

**Kaggle Submission Score:** 0.78708

## Model Performance

- **Cross-Validation Accuracy:** 84.28% (±3.30%)
- **Test Set Accuracy:** 79.33%
- **Precision:** 79.30%
- **Recall:** 79.33%
- **F1-Score:** 79.00%

## Features

### Feature Engineering

1. **Age & Fare Imputation:** Median strategy
2. **Cabin:** Extract first letter only
3. **Family Features:**
   - `FamilySize` = SibSp + Parch + 1
   - `IsAlone` = 1 if traveling alone
4. **Binning:**
   - `AgeGroup`: [0-15, 15-30, 30-45, 45-100]
   - `FareBin`: 5 quantile bins
5. **Title Extraction:** From Name field with rare title consolidation
6. **Interaction Feature:** `Title_Pclass` combination

### Final Features

**Numerical:** FamilySize, IsAlone  
**Categorical:** Pclass, Embarked, Cabin, Title, FareBin, Title_Pclass, AgeGroup  
**Dropped:** PassengerId, Name, Ticket, Age, Fare, SibSp, Parch, Sex

## Model

**Algorithm:** CatBoost Classifier

**Optimization:** Bayesian Search (350 iterations)

**Hyperparameter Search Space:**
- `depth`: 4-10
- `learning_rate`: 0.005-0.3 (log-uniform)
- `iterations`: 100-500
- `l2_leaf_reg`: 1-10
- `border_count`: 32-255

**Cross-Validation:** 5-fold Stratified

## Pipeline

1. Load train/test datasets
2. Feature engineering on training data
3. Impute missing values
4. Train-test split (80/20)
5. StandardScaler for numerical, OneHotEncoder for categorical
6. Bayesian optimization with 5-fold CV
7. Train best model
8. Apply same transformations to test set
9. Generate predictions

## Files

- `catboost-classifier.ipynb` - Main notebook with full pipeline
- `train.csv` - Training dataset
- `test.csv` - Test dataset
- `submission.csv` - Final predictions (161 survived, 257 died)

## Usage

Open and run `catboost-classifier.ipynb` in Kaggle or Jupyter environment. The notebook handles all preprocessing, training, and prediction steps automatically.
