
import palantir_models as pm


class OptimizerAdapter:
    """
    Minimal Model Adapter shell for publishing to Foundry.
    """

    def __init__(self, model, run_id="default"):
        self.model = model
        self.run_id = run_id

    @classmethod
    def api(cls):
        inputs = {
            "input_dataframe": pm.Pandas(columns=[]),
            "input_parameter": pm.Parameter(float, default=1.0)
        }
        outputs = {
            "output_dataframe": pm.Pandas(columns=[])
        }
        return inputs, outputs

    def describe(self):
        # Shown in the Model page UI
        return {
            "type": "optimization-model",
            "run_id": self.run_id,
        }

    def predict(self, input_df):
        # For now just echo back — implement real logic later
        return self.model.selected_assignments_df