import numpy as np
import pandas as pd
import joblib
import config
import os


class CausePredictor:
    """
    Predict stroke causes using ML models
    """
    
    def __init__(self):
        self.rf_model = None
        self.svm_model = None
        self.lr_model = None
        self.scaler = None
        self.label_encoders = None
        self.load_models()
    
    def load_models(self):
        """
        Load trained ML models and preprocessing objects
        """
        try:
            self.rf_model = joblib.load(config.RF_MODEL_PATH)
            self.svm_model = joblib.load(config.SVM_MODEL_PATH)
            self.lr_model = joblib.load(config.LR_MODEL_PATH)
            self.scaler = joblib.load(os.path.join(config.MODEL_DIR, 'scaler.pkl'))
            self.label_encoders = joblib.load(os.path.join(config.MODEL_DIR, 'label_encoders.pkl'))
            print("[*] ML models loaded successfully")
        except Exception as e:
            print(f"[!] Error loading models: {e}")
    
    def preprocess_input(self, patient_data):
        """
        Preprocess patient clinical data
        
        Args:
            patient_data (dict): Dictionary containing patient information
            
        Returns:
            np.array: Preprocessed feature array
        """
        try:
            # Create DataFrame
            df = pd.DataFrame([patient_data])
            
            # Encode categorical variables
            for col, le in self.label_encoders.items():
                if col in df.columns:
                    try:
                        df[col] = le.transform(df[col])
                    except:
                        # Handle unknown categories
                        df[col] = 0
            
            # Scale features
            features_scaled = self.scaler.transform(df)
            
            return features_scaled
        
        except Exception as e:
            print(f"[!] Error preprocessing input: {e}")
            return None
    
    def predict_stroke_risk(self, patient_data, model_type='random_forest'):
        """
        Predict stroke risk using specified model
        
        Args:
            patient_data (dict): Patient clinical data
            model_type (str): Type of model to use
            
        Returns:
            dict: Prediction results
        """
        # Select model
        if model_type == 'random_forest':
            model = self.rf_model
        elif model_type == 'svm':
            model = self.svm_model
        elif model_type == 'logistic_regression':
            model = self.lr_model
        else:
            return {'success': False, 'error': 'Invalid model type'}
        
        if model is None:
            return {'success': False, 'error': 'Model not loaded'}
        
        # Preprocess data
        features = self.preprocess_input(patient_data)
        
        if features is None:
            return {'success': False, 'error': 'Preprocessing failed'}
        
        try:
            # Make prediction
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            return {
                'success': True,
                'prediction': int(prediction),
                'stroke_risk': 'High Risk' if prediction == 1 else 'Low Risk',
                'probability': {
                    'no_stroke': round(float(probability[0]) * 100, 2),
                    'stroke': round(float(probability[1]) * 100, 2)
                },
                'model_used': model_type
            }
        
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def analyze_causes(self, patient_data):
        """
        Analyze potential causes of stroke based on patient data
        
        Args:
            patient_data (dict): Patient clinical data
            
        Returns:
            dict: Analysis of potential causes
        """
        causes = []
        risk_score = 0
        
        # Age factor
        age = patient_data.get('age', 0)
        if age > 65:
            causes.append({
                'factor': 'Age',
                'status': 'High Risk',
                'value': age,
                'impact': 'High',
                'description': 'Age over 65 significantly increases stroke risk'
            })
            risk_score += 25
        elif age > 55:
            causes.append({
                'factor': 'Age',
                'status': 'Moderate Risk',
                'value': age,
                'impact': 'Medium',
                'description': 'Age over 55 increases stroke risk'
            })
            risk_score += 15
        
        # Hypertension
        if patient_data.get('hypertension', 0) == 1:
            causes.append({
                'factor': 'Hypertension',
                'status': 'Present',
                'value': 'Yes',
                'impact': 'High',
                'description': 'High blood pressure is a major stroke risk factor'
            })
            risk_score += 30
        
        # Heart disease
        if patient_data.get('heart_disease', 0) == 1:
            causes.append({
                'factor': 'Heart Disease',
                'status': 'Present',
                'value': 'Yes',
                'impact': 'High',
                'description': 'Heart disease increases stroke risk significantly'
            })
            risk_score += 25
        
        # Glucose level
        glucose = patient_data.get('avg_glucose_level', 0)
        if glucose > 140:
            causes.append({
                'factor': 'High Blood Glucose',
                'status': 'Elevated',
                'value': glucose,
                'impact': 'High',
                'description': 'Elevated glucose levels indicate diabetes risk'
            })
            risk_score += 20
        elif glucose > 100:
            causes.append({
                'factor': 'Blood Glucose',
                'status': 'Slightly Elevated',
                'value': glucose,
                'impact': 'Medium',
                'description': 'Glucose levels above normal range'
            })
            risk_score += 10
        
        # BMI
        bmi = patient_data.get('bmi', 0)
        if bmi > 30:
            causes.append({
                'factor': 'Obesity',
                'status': 'High BMI',
                'value': round(bmi, 2),
                'impact': 'Medium',
                'description': 'Obesity increases stroke risk'
            })
            risk_score += 15
        elif bmi > 25:
            causes.append({
                'factor': 'Overweight',
                'status': 'Elevated BMI',
                'value': round(bmi, 2),
                'impact': 'Low',
                'description': 'Being overweight increases health risks'
            })
            risk_score += 8
        
        # Smoking
        smoking = patient_data.get('smoking_status', 'never smoked')
        if smoking == 'smokes' or smoking == 2:
            causes.append({
                'factor': 'Smoking',
                'status': 'Current Smoker',
                'value': 'Active',
                'impact': 'High',
                'description': 'Smoking significantly increases stroke risk'
            })
            risk_score += 25
        elif smoking == 'formerly smoked' or smoking == 1:
            causes.append({
                'factor': 'Smoking History',
                'status': 'Former Smoker',
                'value': 'Past',
                'impact': 'Medium',
                'description': 'Former smoking still carries some risk'
            })
            risk_score += 10
        
        # Calculate overall risk level
        if risk_score >= 70:
            risk_level = 'Critical'
            risk_color = 'red'
        elif risk_score >= 50:
            risk_level = 'High'
            risk_color = 'orange'
        elif risk_score >= 30:
            risk_level = 'Moderate'
            risk_color = 'yellow'
        else:
            risk_level = 'Low'
            risk_color = 'green'
        
        return {
            'causes': causes,
            'risk_score': min(risk_score, 100),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'total_factors': len(causes)
        }
    
    def get_ensemble_prediction(self, patient_data):
        """
        Get predictions from all models and combine them
        
        Args:
            patient_data (dict): Patient clinical data
            
        Returns:
            dict: Ensemble prediction results
        """
        predictions = {}
        
        # Get predictions from all models
        for model_name in ['random_forest', 'svm', 'logistic_regression']:
            result = self.predict_stroke_risk(patient_data, model_name)
            if result['success']:
                predictions[model_name] = result
        
        if not predictions:
            return {'success': False, 'error': 'All models failed'}
        
        # Calculate ensemble prediction (majority voting)
        votes = [pred['prediction'] for pred in predictions.values()]
        ensemble_prediction = 1 if sum(votes) >= len(votes) / 2 else 0
        
        # Average probabilities
        avg_stroke_prob = np.mean([pred['probability']['stroke'] 
                                   for pred in predictions.values()])
        
        return {
            'success': True,
            'ensemble_prediction': ensemble_prediction,
            'stroke_risk': 'High Risk' if ensemble_prediction == 1 else 'Low Risk',
            'average_probability': round(avg_stroke_prob, 2),
            'individual_predictions': predictions
        }


def test_cause_predictor():
    """
    Test the cause predictor with sample data
    """
    print("\n" + "="*60)
    print("TESTING CAUSE PREDICTOR")
    print("="*60)
    
    predictor = CausePredictor()
    
    # Sample patient data
    sample_patient = {
        'age': 67,
        'gender': 'Male',
        'hypertension': 1,
        'heart_disease': 0,
        'ever_married': 'Yes',
        'work_type': 'Private',
        'Residence_type': 'Urban',
        'avg_glucose_level': 228.69,
        'bmi': 36.6,
        'smoking_status': 'formerly smoked'
    }
    
    print("\nSample Patient Data:")
    for key, value in sample_patient.items():
        print(f"  {key}: {value}")
    
    # Test prediction
    print("\n" + "-"*60)
    print("Random Forest Prediction:")
    print("-"*60)
    result = predictor.predict_stroke_risk(sample_patient, 'random_forest')
    if result['success']:
        print(f"Risk Level: {result['stroke_risk']}")
        print(f"Stroke Probability: {result['probability']['stroke']}%")
    
    # Test cause analysis
    print("\n" + "-"*60)
    print("Cause Analysis:")
    print("-"*60)
    analysis = predictor.analyze_causes(sample_patient)
    print(f"Risk Level: {analysis['risk_level']}")
    print(f"Risk Score: {analysis['risk_score']}/100")
    print(f"\nIdentified Risk Factors ({analysis['total_factors']}):")
    for cause in analysis['causes']:
        print(f"\n  - {cause['factor']}")
        print(f"    Status: {cause['status']}")
        print(f"    Impact: {cause['impact']}")
        print(f"    {cause['description']}")


if __name__ == "__main__":
    import os
    test_cause_predictor()
