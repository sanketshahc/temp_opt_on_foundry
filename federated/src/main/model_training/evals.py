from palantir_models.transforms import ModelInput
from transforms.api import Input, transform, Output
## NOTE: due to bug with foundry, you have to explicitly indicate the model version rid, as below...be sure and update the paramter 
# on every new run of the model.

'''
There are 4 contexts for computing and recording metrics 
to keep in mind when thinking about the post-training / eval phase

Optimizing/Training:
Using the ModelOutput object to create 'experiments' to record training time metrics. 
For example training/validation accuracy on a ml multi-classifier, or in our case, 
average orders per picker, a sparsity matrix showing constraints x variables, 
User for this is the modeler, 

Post-Training Transform:
during the transform, any dataset work that needs to be done with the outputs.
Essentially, anything that needs to be presented at the application layer or ontology backing
This is also for generating the evaluation dataset that you'll use for generating eval metrics
Users for this can be any of the below.  ALso for generating historical record (like to look back on 
from an app) 

Evaluator:
This is for incorporating metrics into (modeling objectives)
Typically wcustom evaluator, that accepts this 'evaluation dataset' and computes metrics. 
This evaluator can accept paramters like which column represents what (making it quasi-general use)
User for this is whoever is deciding to push models to production. 

Application Layer:
Any user facing dashboarding / application
This is workshop etc where you'd have an end-user facing dashboard or applicaiton, showing in our case, 
a histrogram of order count per picker, for example...
The model API input/output definitions are non-exclusive, simply meaning that any column 
in your input makes it through, not just the ones defined, which kind of defeats part of the purpose. 
But in our case, to be totally correct, comparing it to actual time-to-pick values which are historical, 
that would happen at the appication layer, since it really should not be allowed to be passed into the model, 
but we've cut that corner because palantir allows it. 
'''  
### TODO bring in employees from training data, 
## actual assignments as well to see comparison in all metrics....

# @transform(
#     df=Input("ri.foundry.main.dataset.82164bd0-a090-461f-a62c-5f24f2f67bdd"),
#     eval_df=Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/evaluation_data"),
#     picker_order_backing=Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/picker_order_backing_data"),
#     ## NOTE: due to bug with foundry, you have to explicitly indicate the model version rid, as below...
#     model = ModelInput(
#         "ri.models.main.model.8cadc93e-7671-47f9-8c2d-2f5e2fef4912", "ri.models.main.model-version.570693ae-979f-40e3-8a31-db94f935eae5"
#         )
# )
# def compute(model, df, eval_df, picker_order_backing): 
#     # print(model.model_version)
#     df = df.dataframe().toPandas()
#     solution = model.predict(df[["pick_date", "order_number"]])
#     eval_df.write_pandas(df[["pick_date", "order_number", "time_to_pick"]])
#     # build picker–order backing table
#     ro_out = (
#         solution
#         .groupby(["employee_id", "order_number"], as_index=False)
#         .agg("first")
#         [["employee_id", "order_number"]]
#     )
#     ro_out["id"] = ro_out.index + 1
#     picker_order_backing.write_pandas(ro_out)
