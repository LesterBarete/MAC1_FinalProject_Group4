# Social Media Usage and Academic Performance: GPA Prediction

This project explores how students' social media habits, sleep, and stress relate to their academic performance (GPA). It cleans a student social media usage dataset, runs exploratory data analysis, trains regression models to predict GPA, and saves the best model for predicting GPA on new student profiles.

## Dataset

The notebook loads a cleaned, tab-separated file named `social_media_clean.tab` (exported from Orange). The file contains 2,248 rows and 15 usable columns after the Orange header rows are skipped.

| Column | Type | Description |
|---|---|---|
| `Overall_Impact` | Categorical | Self-reported overall impact of social media (e.g., Neutral, Beneficial). Used in EDA only, not as a model feature. |
| `Age` | Numeric | Student age |
| `Gender` | Categorical | Student gender |
| `Academic_Level` | Categorical | Education level (e.g., High School) |
| `Primary_Platform` | Categorical | Main social media platform used |
| `Daily_Usage_Hours` | Numeric | Average daily social media hours |
| `Weekend_Extra_Hours` | Numeric | Additional weekend social media hours |
| `Device_Type` | Categorical | Main device used |
| `Sleep_Duration_Hours` | Numeric | Hours of sleep per night |
| `Sleep_Quality_Score` | Numeric | Self-rated sleep quality |
| `Late_Night_Usage` | Boolean | Whether the student uses social media late at night |
| `Social_Comparison_Frequency` | Categorical | How often the student compares themselves to others online |
| `Perceived_Stress_Score` | Numeric | Perceived stress level |
| `Mental_Health_Index` | Numeric | Mental health index score |
| `Academic_Performance_GPA` | Numeric | **Target variable** |

`Student_ID` is dropped because it is only an identifier.

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

Install them with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## Setup

1. Place `social_media_clean.tab` on your machine.
2. Open the notebook and update `data_path` in the second code cell to the location of your file:

   ```python
   data_path = r'C:\path\to\social_media_clean.tab'
   ```

3. Run the cells in order. The notebook depends on variables created in earlier cells.

## Workflow

### 1. Data loading and cleaning
- Reads the `.tab` file, skipping the three Orange header rows, and assigns column names.
- Drops `Student_ID`.

### 2. Exploratory data analysis
- Histograms with KDE curves for the numeric features.
- Box plot of GPA by `Overall_Impact`.
- Correlation heatmap of the numeric features against GPA.

### 3. Feature preparation
- Numeric features are standardized with `StandardScaler`.
- Categorical features are one-hot encoded with `OneHotEncoder(handle_unknown='ignore')`.
- Both are combined in a `ColumnTransformer` inside a scikit-learn `Pipeline`, so preprocessing is applied consistently during training, testing, and cross-validation.
- The data is split 80/20 (1,798 training rows, 450 test rows) with `random_state=42`.

### 4. Modeling
- **Linear Regression** as a baseline.
- **Random Forest Regressor** with default parameters (100 trees).
- **Tuned Random Forest** using `GridSearchCV` over `n_estimators`, `max_depth`, and `min_samples_split`, with 5-fold cross-validation scored by R².

Each model is evaluated on the test set with R², RMSE, and MAE, and with 5-fold cross-validated R².

### 5. Error analysis and clustering
- Actual vs. predicted GPA scatter plot and residual distribution for the tuned Random Forest.
- List of the five largest absolute prediction errors.
- K-Means clustering (k = 3) on the numeric features to group students, with GPA summarized per cluster.

### 6. Saving and reusing the model
- Saves the tuned model to `social_media_regression_model.pkl`.
- Saves the list of feature names to `model_features.pkl`, so new inputs can be arranged in the correct column order.
- Includes an example that loads both files and predicts the GPA of a hypothetical student.

## Results

| Model | Test R² | Test RMSE | Test MAE | CV R² (mean) |
|---|---|---|---|---|
| Linear Regression | 0.5709 | 0.2575 | 0.2111 | 0.5186 |
| Random Forest (default) | 0.5396 | 0.2667 | 0.2175 | 0.4881 |
| Random Forest (tuned) | 0.5511 | 0.2634 | 0.2142 | 0.4982 |

Tuned Random Forest best parameters: `max_depth=10`, `min_samples_split=5`, `n_estimators=200`.

On the test set, Linear Regression performed best. Clustering separated students into three groups with mean GPAs of about 3.65, 2.93, and 3.39.

## Usage: predicting GPA for a new student

```python
import joblib
import pandas as pd

model = joblib.load('social_media_regression_model.pkl')
features = joblib.load('model_features.pkl')

new_student = pd.DataFrame([{
    'Age': 18,
    'Gender': 'Female',
    'Academic_Level': 'High School',
    'Primary_Platform': 'TikTok',
    'Daily_Usage_Hours': 8.0,
    'Weekend_Extra_Hours': 2.0,
    'Device_Type': 'Smartphone',
    'Sleep_Duration_Hours': 5.5,
    'Sleep_Quality_Score': 2,
    'Late_Night_Usage': 'True',
    'Social_Comparison_Frequency': 'Frequently',
    'Perceived_Stress_Score': 18.0,
    'Mental_Health_Index': 70
}])

predicted_gpa = model.predict(new_student[features])[0]
print(f"Predicted GPA: {predicted_gpa:.2f}")
```

## Project Files

| File | Description |
|---|---|
| `code_project.ipynb` | Main notebook with the full analysis |
| `social_media_clean.tab` | Cleaned input dataset (not included here; required to run) |
| `social_media_regression_model.pkl` | Saved tuned Random Forest model (generated when the notebook runs) |
| `model_features.pkl` | Saved list of model input features (generated when the notebook runs) |

## Limitations

- The data is self-reported, so the measures may be imprecise or biased.
- Model performance is moderate (test R² around 0.55 to 0.57). Predictions should be treated as rough estimates, not reliable forecasts of an individual student's GPA.
- Test-set errors are similar across models, so the difference between Linear Regression and the Random Forest models is small.
- The example student in the notebook is hypothetical.
