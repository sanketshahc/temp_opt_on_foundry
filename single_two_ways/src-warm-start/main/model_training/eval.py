from transforms.api import transform, Input, Output, IncrementalTransformOutput, configure, transform_pandas
from transforms.external.systems import EgressPolicy, Credential, ExportControl, use_external_systems
from palantir_models.transforms import ModelInput
from foundry_ml_metrics import MetricSet
from pyspark.sql import types as T
import matplotlib.pyplot as plt
import pandas as pd
import gurobipy as gp
from scipy.sparse import coo_matrix
from typing import Dict, Union
import sys
import io
import functools
import datetime
from uuid import UUID
import logging 
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)
time_limit = datetime.timedelta(minutes=10)
## TODO assignments should be delpoyed toontology as well

# Trying out function composition!
def add_metrics_decorator(metric_set: MetricSet):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            metrics = func(*args, **kwargs)
            for k, v in metrics.items():
                metric_set.add(name=k,value=v)
            return metrics
        return wrapper
    return decorator


@use_external_systems(
    egress = EgressPolicy("ri.resource-policy-manager.global.network-egress-policy.ab6a7a4f-37a4-4851-9d94-9aba20089423"),
    export = ExportControl(markings=["e0b7045b-f3e9-4cdb-a0a0-95f8003260e3"]),
    creds = Credential("ri.credential..credential.bb978d9e-7690-4aba-a7a2-f838b8c43f19")
)
@configure(["DRIVER_MEMORY_OVERHEAD_EXTRA_LARGE", "DRIVER_CORES_EXTRA_LARGE"], allowed_run_duration=time_limit)
@transform(
    inference_input=Input( "ri.foundry.main.dataset.2aeb376d-d245-41a3-a18c-8bc47a450123"),
    model=ModelInput("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/optimization"),
    metrics_output=Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/metrics_set_out" ),
    pred_out_buffer = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/_pred_buffer"),
) 
def compute_to_save(
    inference_input, 
    model, 
    metrics_output,
    pred_out_buffer,
    egress,
    creds,
    export,
    ):
    # log.info(('dict',model))
    r = False       # starr = False
    t = datetime.datetime.now()
    token_time_limit = time_limit * .1
    params = {
        "TokenServer": creds.get("address"),  # Replace with your actual server
        "ServerPassword": creds.get("password"),
        }
    while not r:
        try:
            env = gp.Env(params=params) # should read from gurobi.lic file by default.
            r = True
            log.info("Gurobi enviroment creation successful")
        except gp.GurobiError as G:
            log.info((G,"\nTrying again..."))
            r = False
        finally:
            d = datetime.datetime.now()-t
            if d.total_seconds() > token_time_limit.total_seconds():
                break

    model.load_authenticated(env)
    #TODO: embed method into the predict method, abstract away.
    inference_input_df = inference_input.dataframe().toPandas()
    prediction = model.predict(inference_input_df)
    pred_out_buffer.write_pandas(prediction)
    rid = model.model_version_rid
    rid = rid[-36:]
    log.info((log.info(("Model version RID:", rid))))
    assert len(rid) == 36, rid
    
    metric_set = MetricSet(
        #Due to deprecation and library changes, model argument is now a UUID with the numerical portion of the model rid.
        model=UUID(rid), 
        input_data=inference_input
        )
    add_metrics = add_metrics_decorator(metric_set) # returns a function
    add_metrics(average_order_per_picker)(prediction)
    add_metrics(general_model_descriptors)(model.model)
    add_metrics(sparsity_chart)(model.model)
    add_metrics(order_histogram)(prediction)
    metric_set.save(metrics_output) # inverted syntax: saves the metrics set INTO the output object.


@transform_pandas(
    Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/picker-order-backing"),
    prediction = Input("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/_pred_buffer"),
)
def compute_ro_backing(prediction):
    ro_out = prediction.groupby(["Picker","Order_Number"]).agg('first').reset_index()
    ro_out = ro_out[["Picker", "Order_Number"]]
    ro_out["id"] = ro_out.index + 1
    ro_out = ro_out.astype({"Picker":int})
    return ro_out


@transform(
    pred_buffer = Input("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/_pred_buffer"),
    optimization_output = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/optimization_output"),
    tracking_output = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/_tracking_output"),
    _historical = Input("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/historical_data")
)
def compute_to_add(
    pred_buffer,
    optimization_output,
    tracking_output,
    _historical
    ):
    p_schemas = [
        T.StructType([
            T.StructField('Nodes', T.StringType()),
            T.StructField('Order_Number', T.StringType()),
            T.StructField('Pick_Date', T.DateType()),
            T.StructField('Ind', T.LongType()),
            T.StructField('Picker', T.StringType())
            ]),
        T.StructType([
            T.StructField('Pick_Date', T.DateType()),
            T.StructField('Avg_Order_Number', T.DoubleType())
            ])
        ]
    prediction = pred_buffer.dataframe().toPandas()
    tracking_output_i = IncrementalTransformOutput(tracking_output, mode="modify")
    p_tracking = tracking_output_i.dataframe(mode='previous', schema=p_schemas[1])
    optimization_output_i = IncrementalTransformOutput(optimization_output,mode='modify')
    p_optimization_output = optimization_output_i.dataframe(mode='previous', schema=p_schemas[0])
    if not prediction.empty:
        append_average_orders = average_order_per_picker(prediction,with_date=True)
        if p_tracking.count() > 1:
            df = pd.concat([p_tracking.toPandas(),append_average_orders]).reset_index(drop=True)
        else:
            _historical = _historical.dataframe().toPandas()
            _historical = _historical.rename(columns={
                "employee_id":"Picker",
                "PICK_START":"Pick_Date",
                "ORDER_NUMBER":"Order_Number"
                })
            h_df = average_order_per_picker(_historical, with_date=True)
            df = pd.concat([h_df,append_average_orders]).reset_index(drop=True)
        tracking_output_i.write_pandas(df)
        if p_optimization_output.count() > 1:
            df = pd.concat([p_optimization_output.toPandas(),prediction]).reset_index(drop=True)
        else:
            df = prediction
        optimization_output_i.write_pandas(df)


## Model Metrics
def general_model_descriptors(model: gp.Model) -> Dict:
    output_buffer = io.StringIO()
    _temp = sys.stdout 
    sys.stdout = output_buffer
    model.printStats()
    val = output_buffer.getvalue()
    sys.stdout = _temp
    ret = dict()
    lines = val.splitlines()
    ret.update({
        "Model Status": model.Status,
        "Number of variables": model.NumVars,
        "Number of constraints": model.NumConstrs,
        "Number of nonzeros": model.NumNZs,
        })
    for i,line in enumerate(reversed(lines)):
        pair = line.split(":")
        if len(pair)==1:
            lines[i-1] += line
            continue
        label = pair[0].strip()
        value = pair[1].strip()
        if value == "":
            continue
        if isinstance(value, list):
            ## TODO: parse string with regex, and depeneding on it assign value.
            for i,v in enumerate(value):
                ret.update({label+str(i):float(v)})
            continue
        try:
            ret.update({label : float(value)})
        except Exception as e:
            log.info(("failed to add metric as float:",e))
            pass
        
    return ret


def average_order_per_picker(prediction: pd.DataFrame, with_date=False) -> Union[Dict, pd.DataFrame]:
    order_count = prediction.groupby("Picker").agg({"Pick_Date": "first", "Order_Number": "nunique"})
    order_count = order_count.groupby("Pick_Date").agg({"Order_Number": "mean"}).rename(columns={
        "Order_Number":"Avg_Order_Number"
    })
    if not with_date:
        log.info(("avgorder", prediction.head(20), order_count.head(20)))
        return {"Average Orders": order_count["Avg_Order_Number"].iloc[0]}
    else:
        return order_count.reset_index()


def sparsity_chart(model: gp.Model) -> dict:
    rows = model.NumConstrs
    cols = model.NumVars
    data = []
    row_indices = []
    col_indices = []
    
    # Build the sparse representation with nonzero entries.
    for i, constr in enumerate(model.getConstrs()):
        expr = model.getRow(constr)
        for j in range(expr.size()):
            var_index = expr.getVar(j).index
            coeff = expr.getCoeff(j)
            if coeff != 0:
                data.append(coeff)
                row_indices.append(i)
                col_indices.append(var_index)
                
    sparse_matrix = coo_matrix((data, (row_indices, col_indices)), shape=(rows, cols))
    
    # Compute figure size proportional to the matrix dimensions.
    # Fix a width, then derive height based on the aspect ratio.
    fig_width = 10
    fig_height = fig_width * (rows / cols) if cols > 0 else 6
    plt.figure(figsize=(fig_width, fig_height))
    
    plt.spy(sparse_matrix, markersize=0.5)
    plt.title("Constraint-Variable Matrix Sparsity")
    plt.xlabel("Variables")
    plt.ylabel("Constraints")
    plt.gca().set_aspect('equal', adjustable='box')
    
    fig = plt.gcf()
    return {"Sparsity Chart": fig}


def order_histogram(prediction) -> plt.Figure:
    order_count = prediction.groupby("Picker").agg({"Order_Number": "nunique"})
    fig, ax = plt.subplots(1, 1)
    ax.bar(order_count.index.values,order_count.Order_Number.values)
    return {"Order Histogram": fig}
    # the days orders by picker? identitiy agnostic.


## Removing explicit change tracking in icnremental sets
    # tracking_prev = tracking_output.dataframe(mode='previous', schema=trk_buffer.schema)
    # optm_prev = optimization_output.dataframe(mode='previous', schema=optm_buffer.schema)
    # buffer_to_out = [
    #     (trk_buffer, tracking_prev, tracking_output),
    #     (optm_buffer, optm_prev, optimization_output)
    #     ]
    # for groups in buffer_to_out:
    #     if groups[0].exceptAll(groups[1]).count() > 0:
    #         groups[2].write_group[2].write_dataframe(groups[0].exceptAll(groups[1]))
    # ## Pyspark makes timestamp frmo pd date, so leaving as object
    # a = trk_buffer_df.toPandas().tail(1)
    # b = _temp.tail(1)
    # if a.equals(b):
    

## Removing Pandas schema conversion function. 
# def convert_schema(df: pd.DataFrame) -> StructType:
#     pandas_to_spark = {
#         "int16": LongType(),
#         "string": StringType(),
#         "object": DateType(),
#         ## Pyspark makes timestamp frmo pd date, so leaving as object
#         # "datetime64[s]": DateType(),
#     }
#     struct_fields = []
#     for col_name, dtype in df.dtypes.items():
#         spark_type = pandas_to_spark.get(str(dtype), StringType())  
#         struct_fields.append(StructField(col_name, spark_type, True))
    
#     return StructType(struct_fields)