from palantir_models.transforms import ModelInput
from transforms.api import Input, transform, Output, lightweight

@lightweight
@transform(
    df=Input("ri.foundry.main.dataset.82164bd0-a090-461f-a62c-5f24f2f67bdd"),
    eval_df=Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ADMM/evaluation_data"),
    picker_order_backing=Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ADMM/picker_order_backing_data"),
    ## NOTE: due to bug with foundry, you have to explicitly indicate the model version rid, as below...
    model = ModelInput("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ADMM/orders_model")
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