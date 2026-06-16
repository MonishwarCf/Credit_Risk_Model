import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import joblib
import os
import warnings

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, roc_auc_score

warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CreditScoringPipeline:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.best_model = None
        self.preprocessor = None
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(os.path.join(self.script_dir, 'outputs'), exist_ok=True)
        os.makedirs(os.path.join(self.script_dir, 'models'), exist_ok=True)

    def load_data(self):
        try:
            self.df = pd.read_csv(self.data_path)
            self.df['total_debt_to_income'] = (self.df['total_outstanding_debt'] + self.df['loan_application_amount']) / self.df['annual_income'].replace(0, 1)
            logger.info(f"Data loaded successfully. Shape: {self.df.shape}")
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def perform_eda(self):
        out_dir = os.path.join(self.script_dir, 'outputs')
        
        plt.figure(figsize=(6,4))
        sns.countplot(x='credit_risk', data=self.df)
        plt.title('Target Variable Distribution')
        plt.savefig(os.path.join(out_dir, 'class_distribution.png'))
        plt.close()

        plt.figure(figsize=(8,5))
        sns.boxplot(x='credit_risk', y='credit_score', data=self.df)
        plt.title('Credit Score vs Credit Risk')
        plt.savefig(os.path.join(out_dir, 'credit_score_vs_risk.png'))
        plt.close()

        num_cols = self.df.select_dtypes(include=['int64', 'float64']).drop(columns=['customer_id'], errors='ignore').columns
        plt.figure(figsize=(12,8))
        sns.heatmap(self.df[num_cols].corr(), annot=False, cmap='coolwarm', fmt=".2f")
        plt.title('Feature Correlation Matrix')
        plt.savefig(os.path.join(out_dir, 'correlation_matrix.png'))
        plt.close()

    def preprocess_data(self):
        leaked_columns = ['credit_risk', 'customer_id', 'late_payment_count', 'loan_default_history', 'fraud_flag']
        X = self.df.drop(columns=leaked_columns, errors='ignore')
        y = self.df['credit_risk']

        num_features = X.select_dtypes(include=['int64', 'float64']).columns
        cat_features = X.select_dtypes(include=['object']).columns

        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, num_features),
                ('cat', cat_transformer, cat_features)
            ])

        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        models = {
            'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=42),
            'Decision Tree': DecisionTreeClassifier(class_weight='balanced',max_depth=5,random_state=42),
            'Random Forest': RandomForestClassifier(class_weight='balanced_subsample', random_state=42),
            'XGBoost': XGBClassifier(scale_pos_weight=1, random_state=42)
        }

        best_score = 0
        for name, model in models.items():
            pipeline = Pipeline(steps=[('preprocessor', self.preprocessor), ('classifier', model)])
            pipeline.fit(X_train, y_train)
            if name == 'Random Forest':
                feature_names = (pipeline.named_steps['preprocessor']
                                .get_feature_names_out())
                importances = pipeline.named_steps['classifier'].feature_importances_
                
                # Create a simple list of the most important features
                feature_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
                print("\nTop 5 features the model is using:")
                print(feature_imp.head(5))
            
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]

            roc_auc = roc_auc_score(y_test, y_proba)
            f1 = f1_score(y_test, y_pred)
            logger.info(f"{name} - ROC-AUC: {roc_auc:.4f}, F1-Score: {f1:.4f}")

            if roc_auc > best_score:
                best_score = roc_auc
                self.best_model = pipeline
                self.best_model_name = name

    def hyperparameter_tuning(self, X_train, y_train):
        rf_pipeline = Pipeline(steps=[
            ('preprocessor', self.preprocessor),
            ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42))
        ])

        param_grid = {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 10, 20],
            'classifier__min_samples_split': [2, 5, 10]
        }

        search = RandomizedSearchCV(rf_pipeline, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, n_iter=5, random_state=42)
        search.fit(X_train, y_train)
        self.best_model = search.best_estimator_

    def save_model(self):
        try:
            full_path = os.path.join(self.script_dir, 'models', 'credit_risk_model.joblib')
            joblib.dump(self.best_model, full_path)
        except Exception as e:
            logger.error(f"Error saving model: {e}")

    def predict(self, applicant_data):
        if self.best_model is None:
            full_path = os.path.join(self.script_dir, 'models', 'credit_risk_model.joblib')
            self.best_model = joblib.load(full_path)

        df_input = pd.DataFrame([applicant_data])
        
        if 'customer_id' in df_input.columns:
            df_input = df_input.drop(columns=['customer_id'])

        if 'total_debt_to_income' not in df_input.columns:
            df_input['total_debt_to_income'] = (df_input.get('total_outstanding_debt', 0) + df_input.get('loan_application_amount', 0)) / df_input.get('annual_income', 1).replace(0, 1)

        prob = self.best_model.predict_proba(df_input)[0][1]
        prediction = self.best_model.predict(df_input)[0]
        print(prediction)
        print(prob)
        
        category = "High Risk" if prob >0.7 else "Low Risk"
        recommendation = "Reject/Review manually" if prob >0.7 else "Approve"

        return {
            "Credit Risk Category": category,
            "Approval Recommendation": recommendation,
            "Probability Score (0-1)": round(prob, 4)
        }

if __name__ == "__main__":
    pipeline = CreditScoringPipeline(data_path="CodeAlpha_Credit_scoring_model\CreditDataSet.csv")
    """pipeline.load_data()
    pipeline.perform_eda()
    X_train, X_test, y_train, y_test = pipeline.preprocess_data()
    pipeline.train_and_evaluate(X_train, X_test, y_train, y_test)
    pipeline.hyperparameter_tuning(X_train, y_train)
    pipeline.save_model()"""

    sample_applicant = {
    'age': 40,
    'gender': 'Male',
    'employment_status': 'Unemployed', # Changed: Unemployed is high risk
    'annual_income': 250000,           # Changed: Significant income drop
    'account_age_months': 60,
    'avg_monthly_balance': 2000,       # Changed: Very low savings
    'num_deposits_per_month': 1,       # Changed: Infrequent activity
    'avg_deposit_amount': 1000,
    'debit_card_usage_frequency': 20,  # Changed: High frequency/low balance
    'debit_card_spending': 3000,
    'mobile_banking_logins': 1,        # Changed: Low engagement
    'online_transfer_frequency': 0,
    'atm_withdrawal_frequency': 8,     # Changed: High ATM usage (often a sign of cash-flow stress)
    'credit_score': 850,               # Changed: Very low
    'num_open_loans': 4,               # Changed: Over-leveraged
    'total_outstanding_debt': 900000,  # Changed: Very high debt
    'late_payment_count': 1,           # Changed: Poor payment track record
    'loan_default_history': 1,         # Changed: Historical default is a major red flag
    'fraud_flag': 0,
    'loan_application_amount': 500000  # Changed: Asking for a large loan despite high debt
}
    
    print("\n--- Prediction for New Applicant ---")
    result = pipeline.predict(sample_applicant) 
    for key, val in result.items():
        print(f"{key}: {val}")