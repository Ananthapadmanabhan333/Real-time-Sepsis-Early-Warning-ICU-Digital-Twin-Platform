import torch
from captum.attr import IntegratedGradients
import shap

class ClinicalExplainer:
    def __init__(self, model):
        self.model = model
        self.ig = IntegratedGradients(model)
        
    def explain_prediction(self, input_tensor, baseline=None):
        """
        Uses Integrated Gradients to explain the temporal importance of features.
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
            
        attributions, delta = self.ig.attribute(input_tensor, baseline, return_convergence_delta=True)
        return attributions
        
    def generate_shap_values(self, background_data, test_data):
        """
        Uses DeepExplainer for SHAP values.
        """
        explainer = shap.DeepExplainer(self.model, background_data)
        shap_values = explainer.shap_values(test_data)
        return shap_values
