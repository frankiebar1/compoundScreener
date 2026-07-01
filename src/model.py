import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def train_classifier(X_train, y_train):
    """
    Trains a random forest classifier using a scaler.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            class_weight='balanced', 
            n_jobs=-1
        ))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline

def predict_scores(pipeline, X_screen):
    """
    Returns the raw confidence probability (0 to 1) for each compound.
    """
    return pipeline.predict_proba(X_screen)[:, 1]