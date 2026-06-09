# Task 1: Term Deposit Subscription Prediction (Bank Marketing)

## Objective
The goal of this project is to build a robust binary classification pipeline to predict whether a bank customer will subscribe to a term deposit (`y = yes/no`) as a result of a direct telemarketing campaign.

## Dataset Description
- **Source:** UCI Machine Learning Repository (Bank Marketing Dataset)
- **Data Shape:** 45,211 rows, 17 features
- **Target Variable:** `y` (Has the client subscribed a term deposit? Binary: `yes` / `no`)
- **Key Characteristics:** The dataset contains demographic data (age, job, marital status), financial data (balance, housing, loan), and campaign interaction details (contact duration, day, month, number of contacts). The target classes are highly imbalanced (~88% 'no' vs ~12% 'yes').

## Approach & Methodology

### 1. Data Cleaning & Feature Engineering
- Checked for missing values (none found).
- Separated features ($X$) and the target variable ($y$).
- Mapped target values (`yes` to `1`, `no` to `0`).
- Processed categorical variables (e.g., `job`, `marital`, `education`, `contact`, `month`) using **One-Hot Encoding** (`pd.get_dummies`), resulting in an expanded set of 42 numeric features to ensure safe mathematical digestion by the models.

### 2. Data Splitting
- Split the dataset into **80% Training data** and **20% Testing data**.
- Used **stratified sampling** (`stratify=y`) to maintain the true 88/12 imbalanced class distribution ratio across both the train and test subsets.

### 3. Model Training
Two distinct models were trained to evaluate performance baselines against ensemble methods:
- **Logistic Regression:** Serves as a fast, linear baseline model.
- **Random Forest Classifier:** An ensemble tree-based algorithm optimized using 100 estimators to capture non-linear feature interactions.

### 4. Evaluation Strategy
The models were comprehensively evaluated using three core metrics tailored for imbalanced data:
- **F1-Score:** Measures the harmonic mean of precision and recall to ensure accuracy on the minority class ('yes').
- **Confusion Matrix:** Evaluates exact counts of True Positives, True Negatives, False Positives, and False Negatives.
- **ROC-AUC Curve:** Assesses the model's capability to distinguish between classes across multiple decision thresholds.

### 5. Explainable AI (XAI)
- Integrated the **SHAP (SHapley Additive exPlanations)** framework via `TreeExplainer` on the Random Forest model.
- Generated a **Beeswarm plot** to evaluate global feature impacts.
- Created a **Waterfall plot** to visualize step-by-step local feature contributions for an individual customer prediction.

## Results & Findings

### Model Performance Summary
- **Logistic Regression:** Achieved a high overall accuracy but suffered from a lower F1-score for the positive subscription class due to dataset imbalance.
- **Random Forest Classifier:** Outperformed Logistic Regression significantly, yielding a superior ROC-AUC score and a much higher F1-score, making it highly effective at detecting actual potential subscribers.

### Core Business Insights (SHAP Interpretations)
- **Duration Impact:** The call duration (`duration`) is consistently identified by SHAP as the single most critical driver of subscription success. Longer conversations serve as a strong proxy for customer interest.
- **Financial Status:** Customers with positive account balances and those without existing housing loans show a higher baseline probability of purchasing a term deposit.
- **Marketing Fatigue:** Higher values in the `campaign` feature (number of contacts made during this campaign) often correlate with lower subscription probability, indicating a point of diminishing returns where repetitive calls alienate clients.

## Final Conclusion
For maximum conversion, the bank should prioritize the **Random Forest model** for customer targeting. Marketing strategies should focus on engaging customers effectively during the initial phases of calls to safely extend conversation duration, while reducing repetitive outreach to individuals who have already been contacted multiple times during the campaign cycle.
