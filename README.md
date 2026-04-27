Loan Prediction using Machine Learning

This project predicts whether a loan application will be approved or not using Logistic Regression and various data preprocessing & feature engineering techniques.

 Project Overview

The goal of this project is to build a machine learning model that can:
* Analyze applicant details
* Identify risk factors
* Predict loan approval status (`loan_approved`)

 Technologies Used

* Python 
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

 Dataset

The dataset contains features like:
* Income
* Loan Amount
* Credit Score
* Age
* Employment Status
* Marital Status

 Exploratory Data Analysis (EDA)

Performed visual analysis using:
* Boxplots (Income vs Loan Approval, Credit Score vs Approval)
* Histograms (Income & Credit Score Distribution)
* Countplots (Categorical feature comparison)
* Correlation Heatmap

 Feature Engineering

Created new meaningful features to improve model performance:
* `income_loan_ratio`
* `loan_burden`
* `risk_score`
* `income_x_age`
* `loan_per_age`
* Log transformations (`income_log`, `loan_amount_log`)
* Binned features (`age_group`, `income_level`, `loan_level`)

 Model Pipeline

Used Scikit-learn Pipeline with:

* StandardScaler** for numerical features
* OneHotEncoder** for categorical features
* Logistic Regression** for classification

 Model Training

* Train-Test Split: 80% training, 20% testing
* Random State: 42

 Model Evaluation

Metrics used:
* Accuracy
* Precision
* Confusion Matrix

 Results
The model predicts loan approval with reasonable accuracy by leveraging:

* Credit Score (strong positive influence)
* Risk Score (negative influence)
* Loan burden and income ratios
  
Feature Importance

Top important features influencing prediction:
* Credit Score
* Risk Score
* Loan Amount
* Income-related engineered features

Visualization

Includes:
* Distribution plots
* Relationship plots
* Correlation heatmap
* Actual vs Predicted scatter plot

How to Run

1. Clone the repository:
git clone https://github.com/your-username/loan-prediction.git

2. Navigate to project folder:
cd loan-prediction

3. Install dependencies:
pip install -r requirements.txt

5. Run the notebook or script.
Model Saving (Optional)
You can save the trained model using:
import joblib
joblib.dump(pipe, "loan_model.pkl")

 Future Improvements

* Try advanced models (Random Forest, XGBoost)
* Hyperparameter tuning
* Deploy as a web app (Streamlit)
* Add real-time prediction UI

Author

Sarfaraz Ali
