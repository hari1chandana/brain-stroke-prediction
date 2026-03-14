"""
Treatment Recommendation Engine
Provides personalized treatment recommendations based on predictions and causes
"""

import config
import pandas as pd


class TreatmentEngine:
    """
    Generate treatment recommendations based on stroke prediction and causes
    """
    
    def __init__(self):
        self.treatment_db = config.TREATMENT_DATABASE
        self.cause_recommendations = config.CAUSE_RECOMMENDATIONS
    
    def get_stroke_type_recommendation(self, stroke_type='ischemic_stroke'):
        """
        Get treatment recommendations based on stroke type
        
        Args:
            stroke_type (str): Type of stroke (ischemic or hemorrhagic)
            
        Returns:
            dict: Treatment recommendations
        """
        if stroke_type not in self.treatment_db:
            stroke_type = 'ischemic_stroke'  # Default
        
        return self.treatment_db[stroke_type]
    
    def get_cause_specific_recommendations(self, identified_causes):
        """
        Get recommendations for specific causes
        
        Args:
            identified_causes (list): List of identified risk factors
            
        Returns:
            dict: Cause-specific recommendations
        """
        recommendations = {}
        
        for cause in identified_causes:
            cause_key = cause['factor'].lower().replace(' ', '_')
            
            # Map common variations
            if 'hypertension' in cause_key or 'blood_pressure' in cause_key:
                cause_key = 'hypertension'
            elif 'glucose' in cause_key or 'diabetes' in cause_key:
                cause_key = 'diabetes'
            elif 'heart' in cause_key:
                cause_key = 'heart_disease'
            elif 'cholesterol' in cause_key:
                cause_key = 'high_cholesterol'
            elif 'bmi' in cause_key or 'obesity' in cause_key or 'overweight' in cause_key:
                continue  # Handle separately
            
            if cause_key in self.cause_recommendations:
                recommendations[cause['factor']] = self.cause_recommendations[cause_key]
        
        return recommendations
    
    def generate_comprehensive_plan(self, prediction_result, cause_analysis, 
                                   stroke_type='ischemic_stroke'):
        """
        Generate comprehensive treatment and management plan
        
        Args:
            prediction_result (dict): Stroke prediction results
            cause_analysis (dict): Cause analysis results
            stroke_type (str): Type of stroke
            
        Returns:
            dict: Comprehensive treatment plan
        """
        plan = {
            'immediate_actions': [],
            'medications': [],
            'lifestyle_modifications': [],
            'monitoring': [],
            'rehabilitation': [],
            'follow_up': []
        }
        
        # If stroke detected or high risk
        stroke_detected = prediction_result.get('has_stroke', False) or prediction_result.get('prediction', 0) == 1
        
        if stroke_detected:
            stroke_treatment = self.get_stroke_type_recommendation(stroke_type)
            
            plan['immediate_actions'] = stroke_treatment['emergency_actions']
            plan['medications'] = stroke_treatment['medications']
            plan['rehabilitation'] = stroke_treatment['rehabilitation']
            plan['lifestyle_modifications'] = stroke_treatment['lifestyle_changes']
        
        # Add preventive medications for high-risk patients
        risk_level = cause_analysis.get('risk_level', 'Low') if cause_analysis else 'Low'
        if not stroke_detected and risk_level in ['High', 'Critical']:
            plan['medications'] = [
                'Low-dose aspirin (consult physician)',
                'Blood pressure medications if needed',
                'Cholesterol-lowering medications if indicated'
            ]
        
        # Risk factor specific recommendations
        if cause_analysis and 'causes' in cause_analysis:
            cause_recs = self.get_cause_specific_recommendations(cause_analysis['causes'])
            
            # Add cause-specific recommendations
            for factor, recommendations in cause_recs.items():
                plan['lifestyle_modifications'].extend(recommendations)
        
        # General monitoring based on risk level
        risk_level = cause_analysis.get('risk_level', 'Low')
        
        if risk_level in ['Critical', 'High']:
            plan['monitoring'] = [
                'Daily blood pressure monitoring',
                'Weekly weight tracking',
                'Blood glucose monitoring (if diabetic)',
                'Monthly doctor visits',
                'Quarterly comprehensive health check-up',
                'Annual brain imaging (MRI/CT)',
                'Keep symptom diary'
            ]
            plan['follow_up'] = [
                'Neurologist consultation within 1 week',
                'Cardiologist evaluation',
                'Nutritionist consultation',
                'Physical therapy assessment'
            ]
        elif risk_level == 'Moderate':
            plan['monitoring'] = [
                'Weekly blood pressure checks',
                'Monthly weight monitoring',
                'Bi-monthly doctor visits',
                'Semi-annual comprehensive check-up',
                'Annual health screening'
            ]
            plan['follow_up'] = [
                'Primary care physician visit within 2 weeks',
                'Nutritionist consultation recommended',
                'Annual specialist review'
            ]
        else:
            plan['monitoring'] = [
                'Monthly blood pressure checks',
                'Quarterly weight monitoring',
                'Annual health check-up',
                'Maintain healthy lifestyle habits'
            ]
            plan['follow_up'] = [
                'Annual primary care physician visit',
                'Continue preventive care'
            ]
        
        # Remove duplicates
        for key in plan:
            plan[key] = list(set(plan[key]))
        
        return plan
    
    def get_emergency_protocol(self):
        """
        Get F.A.S.T. emergency protocol for stroke recognition
        
        Returns:
            dict: Emergency stroke protocol
        """
        return {
            'FAST_protocol': {
                'F': {
                    'title': 'Face Drooping',
                    'description': 'Does one side of the face droop or is it numb?',
                    'action': 'Ask the person to smile. Is the smile uneven?'
                },
                'A': {
                    'title': 'Arm Weakness',
                    'description': 'Is one arm weak or numb?',
                    'action': 'Ask the person to raise both arms. Does one arm drift downward?'
                },
                'S': {
                    'title': 'Speech Difficulty',
                    'description': 'Is speech slurred or hard to understand?',
                    'action': 'Ask the person to repeat a simple phrase. Is their speech slurred or strange?'
                },
                'T': {
                    'title': 'Time to Call 911',
                    'description': 'If you observe any of these signs, call 911 immediately',
                    'action': 'Note the time when symptoms first appeared'
                }
            },
            'additional_symptoms': [
                'Sudden numbness or weakness in the leg',
                'Sudden confusion or trouble understanding',
                'Sudden trouble seeing in one or both eyes',
                'Sudden trouble walking or loss of balance',
                'Sudden severe headache with no known cause'
            ],
            'critical_actions': [
                'Call emergency services (911) immediately',
                'Note the exact time symptoms started',
                'Do NOT give aspirin or other medications',
                'Keep the person calm and comfortable',
                'Do NOT give food or drink',
                'Stay with the person until help arrives'
            ]
        }
    
    def generate_prevention_plan(self, cause_analysis):
        """
        Generate stroke prevention plan for at-risk individuals
        
        Args:
            cause_analysis (dict): Risk factor analysis
            
        Returns:
            dict: Prevention strategies
        """
        prevention = {
            'primary_prevention': [
                'Control blood pressure (target: <120/80 mmHg)',
                'Manage diabetes (HbA1c <7%)',
                'Maintain healthy cholesterol levels',
                'Achieve and maintain healthy weight (BMI 18.5-24.9)',
                'Exercise regularly (150 min moderate activity/week)',
                'Eat heart-healthy diet (Mediterranean or DASH diet)',
                'Quit smoking and avoid secondhand smoke',
                'Limit alcohol consumption',
                'Manage stress through relaxation techniques',
                'Get adequate sleep (7-8 hours/night)'
            ],
            'dietary_recommendations': {
                'increase': [
                    'Fruits and vegetables (5+ servings/day)',
                    'Whole grains',
                    'Lean proteins (fish, poultry, legumes)',
                    'Nuts and seeds',
                    'Olive oil and healthy fats',
                    'Low-fat dairy products',
                    'Water intake (8+ glasses/day)'
                ],
                'decrease': [
                    'Sodium (<2300mg/day, ideally <1500mg)',
                    'Saturated fats',
                    'Trans fats',
                    'Red and processed meats',
                    'Sugary foods and beverages',
                    'Refined carbohydrates',
                    'Alcohol'
                ]
            },
            'exercise_plan': {
                'aerobic': [
                    'Brisk walking (30 min, 5 days/week)',
                    'Swimming or water aerobics',
                    'Cycling',
                    'Dancing',
                    'Jogging (if able)'
                ],
                'strength': [
                    'Resistance training (2-3 days/week)',
                    'Body weight exercises',
                    'Light weight lifting'
                ],
                'flexibility': [
                    'Yoga or stretching daily',
                    'Tai chi for balance and relaxation'
                ]
            },
            'stress_management': [
                'Meditation (10-20 min daily)',
                'Deep breathing exercises',
                'Progressive muscle relaxation',
                'Mindfulness practices',
                'Hobbies and recreational activities',
                'Social connections and support groups',
                'Professional counseling if needed'
            ]
        }
        
        # Customize based on risk level
        risk_level = cause_analysis.get('risk_level', 'Low')
        
        if risk_level in ['Critical', 'High']:
            prevention['medical_interventions'] = [
                'Consider antiplatelet therapy (consult doctor)',
                'Blood pressure medications as prescribed',
                'Cholesterol-lowering medications (statins)',
                'Diabetes medications if needed',
                'Regular medical monitoring'
            ]
        
        return prevention
    
    def format_treatment_report(self, patient_name, prediction_result, 
                               cause_analysis, treatment_plan):
        """
        Format comprehensive treatment report
        
        Args:
            patient_name (str): Patient name
            prediction_result (dict): Prediction results
            cause_analysis (dict): Cause analysis
            treatment_plan (dict): Treatment plan
            
        Returns:
            str: Formatted report
        """
        report = f"""
{'='*80}
STROKE RISK ASSESSMENT AND TREATMENT RECOMMENDATION REPORT
{'='*80}

Patient Name: {patient_name}
Report Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*80}
ASSESSMENT SUMMARY
{'='*80}

Stroke Detection: {prediction_result.get('result', 'N/A')}
Risk Level: {cause_analysis.get('risk_level', 'N/A')}
Risk Score: {cause_analysis.get('risk_score', 0)}/100

{'='*80}
IDENTIFIED RISK FACTORS
{'='*80}
"""
        
        if 'causes' in cause_analysis:
            for idx, cause in enumerate(cause_analysis['causes'], 1):
                report += f"""
{idx}. {cause['factor']}
   Status: {cause['status']}
   Impact: {cause['impact']}
   Description: {cause['description']}
"""
        
        report += f"""
{'='*80}
TREATMENT RECOMMENDATIONS
{'='*80}

"""
        
        if prediction_result.get('has_stroke', False):
            report += """
⚠️  EMERGENCY ACTIONS (IF STROKE SUSPECTED)
"""
            for action in treatment_plan['immediate_actions']:
                report += f"   • {action}\n"
        
        report += """
💊 MEDICATIONS
"""
        for med in treatment_plan['medications'][:5]:
            report += f"   • {med}\n"
        
        report += """
🏃 LIFESTYLE MODIFICATIONS
"""
        for lifestyle in treatment_plan['lifestyle_modifications'][:8]:
            report += f"   • {lifestyle}\n"
        
        report += """
📊 MONITORING REQUIREMENTS
"""
        for monitor in treatment_plan['monitoring']:
            report += f"   • {monitor}\n"
        
        report += """
🏥 FOLLOW-UP CARE
"""
        for followup in treatment_plan['follow_up']:
            report += f"   • {followup}\n"
        
        if treatment_plan['rehabilitation']:
            report += """
♿ REHABILITATION PROGRAMS
"""
            for rehab in treatment_plan['rehabilitation']:
                report += f"   • {rehab}\n"
        
        report += f"""
{'='*80}
DISCLAIMER
{'='*80}

This report is generated based on AI analysis and should NOT replace professional
medical advice. Please consult with qualified healthcare providers for proper
diagnosis and treatment. In case of emergency, call 911 immediately.

{'='*80}
"""
        
        return report


def test_treatment_engine():
    """
    Test the treatment engine
    """
    print("\n" + "="*80)
    print("TESTING TREATMENT ENGINE")
    print("="*80)
    
    engine = TreatmentEngine()
    
    # Sample prediction result
    prediction = {
        'has_stroke': True,
        'result': 'Stroke Detected',
        'confidence': 0.87
    }
    
    # Sample cause analysis
    causes = {
        'risk_level': 'High',
        'risk_score': 75,
        'causes': [
            {
                'factor': 'Hypertension',
                'status': 'Present',
                'impact': 'High',
                'description': 'High blood pressure detected'
            },
            {
                'factor': 'Age',
                'status': 'High Risk',
                'impact': 'High',
                'description': 'Age over 65'
            }
        ]
    }
    
    # Generate treatment plan
    plan = engine.generate_comprehensive_plan(prediction, causes)
    
    print("\nTreatment Plan Generated:")
    print(f"\nImmediate Actions: {len(plan['immediate_actions'])}")
    print(f"Medications: {len(plan['medications'])}")
    print(f"Lifestyle Changes: {len(plan['lifestyle_modifications'])}")
    print(f"Monitoring: {len(plan['monitoring'])}")
    
    # Get emergency protocol
    print("\n" + "-"*80)
    print("F.A.S.T. Protocol:")
    print("-"*80)
    protocol = engine.get_emergency_protocol()
    for key, value in protocol['FAST_protocol'].items():
        print(f"\n{key}: {value['title']}")
        print(f"   {value['description']}")
    
    # Generate report
    report = engine.format_treatment_report(
        "John Doe", prediction, causes, plan
    )
    print("\n" + "="*80)
    print("SAMPLE REPORT GENERATED")
    print("="*80)
    print(report[:500] + "...")


if __name__ == "__main__":
    import pandas as pd
    test_treatment_engine()