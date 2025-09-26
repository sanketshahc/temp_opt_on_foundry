import datetime
import pandas as pd
import numpy as np
from transforms.api import transform, Input, Output, configure, incremental
from pyspark.sql import types as T
from functools import wraps
from foundry_sdk import UserTokenAuth, FoundryClient
import logging
import io
log = logging.getLogger(__name__)
# ADMM tuning
LOG_SCHEMA = T.StructType([
    T.StructField("run_id", T.StringType(), True),
    T.StructField("iter", T.IntegerType(), True),
    T.StructField("y_emp", T.DoubleType(), True),
    T.StructField("y_ord", T.DoubleType(), True),
    T.StructField("z", T.DoubleType(), True),
    T.StructField("lam", T.DoubleType(), True),
    T.StructField("rho", T.DoubleType(), True),
    T.StructField("r_pri", T.DoubleType(), True),
    T.StructField("s_du", T.DoubleType(), True),
    T.StructField("timestamp", T.TimestampType(), True),
])
PATH = "/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ADMM"
URL = "https://fujitsu-presales01.palantirfoundry.com/"
ORDERS_LOG_RID = "ri.foundry.main.dataset.fb8ce4f1-cd50-4324-878c-a25cbffca5d3"
EMPLOYEE_LOG_RID = "ri.foundry.main.dataset.40688414-5a57-4cf4-bf4f-d17d2d1e3c83"
RHO0    = 1.0     # initial penalty parameter ρ
LAM0    = 0.0     # initial dual variable λ
K_MAX   = 30      # maximum number of ADMM iterations
EPS_PRI = 1e-3    # primal residual tolerance (‖y - z‖)
EPS_DU  = 1e-3    # dual residual tolerance (ρ‖z^k - z^(k-1)‖)
MU      = 10.0    # residual balance threshold (μ: when r_pri > μ*s_du or vice versa)
TAU_INC = 2.0     # multiplicative factor to increase ρ (tighten consensus)
TAU_DEC = 2.0     # multiplicative factor to decrease ρ (loosen consensus)
seed = pd.DataFrame([{
        "iter": np.int32(0),
        "y_emp": np.float64(0),
        "y_ord": np.float64(1e6),
        "z": np.float64(.5e6),
        "lam": np.float64(LAM0),
        "rho": np.float64(RHO0),
        "r_pri": np.float64(.5e6),
        "s_du": np.float64(.5e6),
        "timestamp": pd.Timestamp(
            datetime.datetime.utcnow()
            ),
    }])
TRANSFORMS = list()
TRANSFORM_ARGS = {
    'run_id': Input(f"{PATH}/run_id"),
    'coord_log': Output(f"{PATH}/coord_log"),
    'foundry_token': Input(f"{PATH}/foundry_sdk_token")
    }


@incremental(snapshot_inputs=['run_id','foundry_token'])
@transform(**TRANSFORM_ARGS)
def compute(
    ctx,
    foundry_token,
    coord_log,
    run_id
    ):
    run_id = str(run_id.dataframe().toPandas().iloc[0,0])
    auth_token = UserTokenAuth(
        foundry_token.dataframe().toPandas().iloc[0,0]
        )
    F = FoundryClient(auth_token, URL).datasets.Dataset
    orders_log  = F.read_table(ORDERS_LOG_RID, format="CSV")
    orders_log = io.BytesIO(orders_log)
    orders_log_df = pd.read_csv(orders_log)
    employees_log = F.read_table(EMPLOYEE_LOG_RID,format="CSV")
    employees_log = io.BytesIO(employees_log)
    employees_log_df = pd.read_csv(employees_log)
    c_df = coord_log.dataframe(mode='previous', schema=LOG_SCHEMA).toPandas()
    assert len(c_df) == max(len(orders_log_df), len(employees_log_df))
    if not run_id in c_df["run_id"].value_counts():
        row_zero = seed.copy()  
        row_zero["run_id"] =  run_id
        row_zero = row_zero.reindex(
            columns = ["run_id",] + row_zero.columns.tolist()[:-1]
            )        
        row_zero = ctx.spark_session.createDataFrame(row_zero,schema=LOG_SCHEMA)
        coord_log.write_dataframe(row_zero)
        return
    if not len(employees_log_df[employees_log_df["run_id"]== run_id]) == \
    len(orders_log_df[orders_log_df["run_id"]==run_id]):
        return # wait for next trigger
    # coord_log = IncrementalTransformOutput(coord_log, mode="modify")
    coord_log_df = coordinator_step(run_id, orders_log, employees_log, coord_log)
    coord_log_df = ctx.spark_session.createDataFrame(coord_log_df,schema=LOG_SCHEMA)
    coord_log.write_dataframe(coord_log_df)


def coordinator_step(run_id, orders_pdf, employees_pdf, coord_log):
    orders_pdf["timestamp"] = pd.to_datetime(orders_pdf["timestamp"])
    employees_pdf["timestamp"] = pd.to_datetime(employees_pdf["timestamp"])
    # latest aligned k
    k = int(min(orders_pdf["iter"].max(), employees_pdf["iter"].max()))
    o_k = orders_pdf[orders_pdf["iter"] == k].sort_values("timestamp").iloc[-1]
    e_k = employees_pdf[employees_pdf["iter"] == k].sort_values("timestamp").iloc[-1]
    y_ord_k = float(o_k["y_ord"])
    y_emp_k = float(e_k["y_emp"])

    # previous coordinator state (guaranteed non-empty because compute seeds row_zero)
    prev_pdf = coord_log.dataframe("previous", schema=LOG_SCHEMA).toPandas()
    prev_pdf = prev_pdf[prev_pdf["run_id"] == run_id]
    last_row = prev_pdf.sort_values(["iter", "timestamp"]).iloc[-1]
    last_iter_written = int(last_row["iter"])
    z_prev = float(last_row["z"])
    lam    = float(last_row["lam"])
    rho    = float(last_row["rho"])

    # guard: already wrote this iter or hit K_MAX
    if last_iter_written >= (k + 1) or last_iter_written >= K_MAX:
        return None

    # ADMM update (replace z_next with your real consensus update)
    z_next = 0.5 * (y_emp_k + y_ord_k)
    r_pri  = abs(y_emp_k - z_next)
    s_du   = abs(rho * (z_next - z_prev))

    # adaptive rho (keep u = lam/rho invariant)
    if r_pri > MU * s_du:
        rho *= TAU_INC
        lam /= TAU_INC
    elif s_du > MU * r_pri and rho > 1e-12:
        rho /= TAU_DEC
        lam *= TAU_DEC

    # dual update
    lam = lam + rho * (y_emp_k - z_next)

    # build the next row
    out_pdf = pd.DataFrame([{
        "run_id": run_id,
        "iter": k + 1,
        "y_emp": y_emp_k,
        "y_ord": y_ord_k,
        "z": z_next,
        "lam": lam,
        "rho": rho,
        "r_pri": r_pri,
        "s_du": s_du,
        "timestamp": datetime.datetime.utcnow(),
    }])

    return out_pdf