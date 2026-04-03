import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork # Updated Import
from pgmpy.estimators import MaximumLikelihoodEstimator
import joblib

def train():
    df = pd.read_csv('data/Student_Performance.csv')
    
    # Preprocessing
    df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
    df['Prev_Score_Bin'] = pd.cut(df['Previous Scores'], bins=[0, 60, 80, 101], labels=[0, 1, 2])
    df['Perf_Bin'] = pd.cut(df['Performance Index'], bins=[0, 45, 70, 101], labels=[0, 1, 2])

    # Defining the structure using DiscreteBayesianNetwork
    model = DiscreteBayesianNetwork([
        ('Hours Studied', 'Perf_Bin'),
        ('Prev_Score_Bin', 'Perf_Bin'),
        ('Sleep Hours', 'Perf_Bin'),
        ('Extracurricular Activities', 'Perf_Bin')
    ])

    # Fitting
    model.fit(df, estimator=MaximumLikelihoodEstimator)

    # Saving
    joblib.dump(model, 'models/bayesian_model.pkl')
    print("Model trained using DiscreteBayesianNetwork!")

if __name__ == "__main__":
    train()