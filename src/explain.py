import shap
import joblib
import pandas as pd

# Load model
model = joblib.load('models/model.pkl')

def get_shap_values(X_sample):
    try:
        explainer = shap.TreeExplainer(model)

        if not isinstance(X_sample, pd.DataFrame):
            X_sample = pd.DataFrame(X_sample)

        shap_values = explainer.shap_values(X_sample)
        return shap_values

    except Exception as e:
        print("SHAP Error:", e)
        return None