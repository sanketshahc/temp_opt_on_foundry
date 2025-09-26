from palantir_models.transforms import ModelInput
from transforms.api import Input, transform, Output
## NOTE: due to bug with foundry, you have to explicitly indicate the model version rid, as below...be sure and update the paramter 
# on every new run of the model.
### TODO bring in employees from training data, 
## actual assignments as well to see comparison in all metrics....

# ## make the dataset for evaluation:

#   expected_cols = {
#                 'Order_Number': 'string',
#                 'Item_i':       'string',
#                 'Item_j':       'string',
#                 'Employee_Id':  'string',
#                 'In_Trip':      'boolean'
#             }

# Dataset([
    #     (Order Number, str),
    #     (Time to Pick, float),
    #     (Pick Date, date),
    #     (Item ID, str).
    #     (Employee ID, integer), (only the assigned! from the model solution)
    #     (Time, float) _ from the model solutoin
    #     (Index, int), _ from the model solution.
    #     *assigned, prefiltered*
    # ])
@transform(
    df=Input("ri.foundry.main.dataset.82164bd0-a090-461f-a62c-5f24f2f67bdd"),
    eval_df=Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/evaluation_data"),
    picker_order_backing=Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/picker_order_backing_data"),
    ## NOTE: due to bug with foundry, you have to explicitly indicate the model version rid, as below...
    model = ModelInput(
        "ri.models.main.model.8cadc93e-7671-47f9-8c2d-2f5e2fef4912", "ri.models.main.model-version.570693ae-979f-40e3-8a31-db94f935eae5"
        )
)
def compute(model, df, eval_df, picker_order_backing): 
    # print(model.model_version)
    df = df.dataframe().toPandas()
    eval_df.write_pandas(df[["pick_date", "order_number", "time_to_pick"]])
    solution = model.predict(df[["pick_date", "order_number"]])
    # build picker–order backing table
    ro_out = (
        solution
        .groupby(["employee_id", "order_number"], as_index=False)
        .agg("first")
        [["employee_id", "order_number"]]
    )
    ro_out["id"] = ro_out.index + 1
    picker_order_backing.write_pandas(ro_out)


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

=======
In Foundry, we can deploy models in several ways, depending on the complexity of the lifecycle management and 
handling requirements. Stepping from least to most complex, we can 
1. Deploy directly to Foundry managed containers.
2. Link direct deployment above to Foundry Function.
3. Submit to Modeling Objective project and manage staging to production releases.
4. Deploy Modeling Objective as batch or live (live also can be linked to function).

1. From within the model asset UI, deploys to isolated container and provides endpoint you can hit from 
within Foundry or externally with Foundry bearer token. This is the only kind of deployment that definitely 
updates everytime you retrain (or rerun the transform repo). 

2. Wraps above in a Foundry function to enable more logic on query/output. Once you link (or 'publish')
 to a function, you can use all of the interfaces and services available to the Foundry function primitive. 
 Namely, you will then be able to pull it into other functions to compose your logic with different functions. 
These functions are query-able from the platform sdk as well as the ontology sdk, so it's quite flexible. This 
function will automatically use the mose recent model version, unless that version had an api change 
(different type or schema). In that case you have to re-publish the function. Note that it takes some 
time for your model function to show up in search results and for a while you may get different search 
results depending on which searchbox you use.

3. If you require more elaborate and/or collaborative workflows for evaluating and releasing, you should use
"Modeling Objectives" as a kind of modeling project management application. A Modeling Objective may have 
multiple versions of multiple models within it. You can submit the model to your Modeling Objective from the 
model asset UI, or you can bring it in from the Modeling Objective UI. Note that this submittal cannot be automated,
a human is necessarily in the loop at that step. You're meant to follow the staging/production release conventions 
here for your model versions once you complete the eval and deem appropriate.  

4. Once you have defined your staging and production deployments for a given model, anytime you mark a version 
of the model as staging or production release, it will deploy as defined. These can be live or batch deployments. 
Live deployments work exactly as above. Batch deployments are essentially just pipeline transforms, but managed through 
Modeling Objectives instead of code-repos. That way you get some of the roll-back and eval abilities.

Edge Case Example:
For instance, if we wanted to re-optimze from a "warm start", we'd need to do several things differently, 
because of the quirks of gurobi licensing. First of all, we would have to use a python function library instead 
of typescript. We'd need to:
a) authenicate the env object in the python function repo, and then 
b) use the more complicated gurobi implementation that saves MIPS as well as SOL files, revised such that
the load_authenticated method is called from within the predict function (the main function call) and 
c) the authenticated env from the gurobi token server would need to be passed in as a paramter to the model api, which
then would inject the authenticated env into the gurobi model object for a warm start. 
d) you'd need to call the http end point directly from the python function because you can't
deploy directly to a python function as of yet....
'''  