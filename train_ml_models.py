"""
Machine Learning Models Training for Cause Prediction
Trains Random Forest, SVM, and Logistic Regression models
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_score, recall_score, f1_score)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import config
import os


class CausePredictionModels:
    """
    Train multiple ML models for stroke cause prediction
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_and_preprocess_data(self):
        """
        Load and preprocess clinical data
        """
        print("\n[*] Loading clinical data...")
        
        # Check if file exists, if not create sample data
        if not os.path.exists(config.CLINICAL_DATA_PATH):
            print("[*] Clinical data not found. Creating sample dataset...")
            self.create_sample_dataset()
        
        # Load data
        df = pd.read_csv(config.CLINICAL_DATA_PATH)
        print(f"[*] Dataset shape: {df.shape}")
        print(f"[*] Columns: {list(df.columns)}")
        
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        # Encode categorical variables
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'stroke':  # Don't encode target variable yet
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
        
        # Separate features and target
        X = df.drop('stroke', axis=1)
        y = df['stroke']
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE,
            stratify=y
        )
        
        # Scale features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        # Save scaler
        joblib.dump(self.scaler, os.path.join(config.MODEL_DIR, 'scaler.pkl'))
        joblib.dump(self.label_encoders, os.path.join(config.MODEL_DIR, 'label_encoders.pkl'))
        
        print(f"[*] Training set: {self.X_train.shape}")
        print(f"[*] Test set: {self.X_test.shape}")
        
        return X.columns.tolist()
    
    def create_sample_dataset(self):
        """
        Create sample clinical dataset for demonstration
        """
        np.random.seed(config.RANDOM_STATE)
        n_samples = 1000
        
        data = {
            'age': np.random.randint(30, 90, n_samples),
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'hypertension': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'heart_disease': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'ever_married': np.random.choice(['Yes', 'No'], n_samples, p=[0.7, 0.3]),
            'work_type': np.random.choice(['Private', 'Self-employed', 'Govt_job', 'children'], n_samples),
            'Residence_type': np.random.choice(['Urban', 'Rural'], n_samples),
            'avg_glucose_level': np.random.uniform(70, 250, n_samples),
            'bmi': np.random.uniform(18, 45, n_samples),
            'smoking_status': np.random.choice(['never smoked', 'formerly smoked', 'smokes'], n_samples),
            'stroke': np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
        }
        
        df = pd.DataFrame(data)
        os.makedirs(config.DATASET_DIR, exist_ok=True)
        df.to_csv(config.CLINICAL_DATA_PATH, index=False)
        print(f"[*] Sample dataset created at: {config.CLINICAL_DATA_PATH}")
    
    def train_random_forest(self):
        """
        Train Random Forest classifier
        """
        print("\n[*] Training Random Forest...")
        
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        rf = RandomForestClassifier(random_state=config.RANDOM_STATE, class_weight='balanced')

        # Grid search
        grid_search = GridSearchCV(
            rf, param_grid, cv=5, scoring='recall_macro', n_jobs=-1, verbose=1)
        grid_search.fit(self.X_train, self.y_train)
        
        # Best model
        best_rf = grid_search.best_estimator_
        print(f"[*] Best parameters: {grid_search.best_params_}")
        
        # Save model
        joblib.dump(best_rf, config.RF_MODEL_PATH)
        self.models['Random Forest'] = best_rf
        
        return best_rf
    
    def train_svm(self):
        """
        Train Support Vector Machine
        """
        print("\n[*] Training SVM...")
        
        # Hyperparameter tuning
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        }
        
        svm = SVC(probability=True, random_state=config.RANDOM_STATE, class_weight='balanced')
        
        # Grid search
        grid_search = GridSearchCV(
            svm, param_grid, cv=5, scoring='recall_macro', n_jobs=-1, verbose=1)
        grid_search.fit(self.X_train, self.y_train)
        
        # Best model
        best_svm = grid_search.best_estimator_
        print(f"[*] Best parameters: {grid_search.best_params_}")
        
        # Save model
        joblib.dump(best_svm, config.SVM_MODEL_PATH)
        self.models['SVM'] = best_svm
        
        return best_svm
    
    def train_logistic_regression(self):
        """
        Train Logistic Regression
        """
        print("\n[*] Training Logistic Regression...")
        
        # Hyperparameter tuning
        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'liblinear']
        }

        lr = LogisticRegression(random_state=config.RANDOM_STATE, max_iter=1000, class_weight='balanced')

        # Grid search
        grid_search = GridSearchCV(
            lr, param_grid, cv=5, scoring='recall_macro', n_jobs=-1, verbose=1
        )
        grid_search.fit(self.X_train, self.y_train)
        
        # Best model
        best_lr = grid_search.best_estimator_
        print(f"[*] Best parameters: {grid_search.best_params_}")
        
        # Save model
        joblib.dump(best_lr, config.LR_MODEL_PATH)
        self.models['Logistic Regression'] = best_lr
        
        return best_lr
    
    def evaluate_model(self, model, model_name):
        """
        Evaluate model performance
        """
        print(f"\n{'='*60}")
        print(f"EVALUATING {model_name.upper()}")
        print('='*60)
        
        # Predictions
        y_pred = model.predict(self.X_test)
        
        # Metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted')
        recall = recall_score(self.y_test, y_pred, average='weighted')
        f1 = f1_score(self.y_test, y_pred, average='weighted')
        
        print(f"\nAccuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['No Stroke', 'Stroke'],
                   yticklabels=['No Stroke', 'Stroke'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        filename = f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
        plt.savefig(os.path.join(config.MODEL_DIR, filename))
        plt.close()
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    def compare_models(self):
        """
        Compare all trained models
        """
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        results = {}
        for name, model in self.models.items():
            results[name] = self.evaluate_model(model, name)
        
        # Create comparison DataFrame
        df_results = pd.DataFrame(results).T
        print("\n")
        print(df_results)
        
        # Save results
        df_results.to_csv(os.path.join(config.MODEL_DIR, 'model_comparison.csv'))
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        titles = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx // 2, idx % 2]
            df_results[metric].plot(kind='bar', ax=ax, color='skyblue')
            ax.set_title(f'{title} Comparison', fontsize=14, fontweight='bold')
            ax.set_ylabel(title)
            ax.set_xlabel('Model')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(config.MODEL_DIR, 'model_comparison.png'))
        plt.close()
        return df_results
def main():
    print("=" * 80)
    print("STROKE CAUSE PREDICTION - ML MODELS TRAINING")
    print("=" * 80)
    # Initialize
    trainer = CausePredictionModels()

    # Load and preprocess data
    print("\n[1/5] Loading and preprocessing data...")
    feature_names = trainer.load_and_preprocess_data()

    # Train Random Forest
    print("\n[2/5] Training Random Forest...")
    trainer.train_random_forest()

    # Train SVM
    print("\n[3/5] Training SVM...")
    trainer.train_svm()

    # Train Logistic Regression
    print("\n[4/5] Training Logistic Regression...")
    trainer.train_logistic_regression()

    # Compare models
    print("\n[5/5] Comparing models...")
    comparison_results = trainer.compare_models()

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"\nModels saved in: {config.MODEL_DIR}")
    print("\nTrained Models:")
    print("  - Random Forest:", config.RF_MODEL_PATH)
    print("  - SVM:", config.SVM_MODEL_PATH)
    print("  - Logistic Regression:", config.LR_MODEL_PATH)


if __name__ == '__main__':
    main()