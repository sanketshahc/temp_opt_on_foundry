from palantir_models.transforms import ModelOutput
from palantir_models.experiments import ErrorHandlerType
from transforms.api import Input, transform, Output, IncrementalTransformOutput
from transforms.external.systems import external_systems, Source
from main.model_adapters.mod_adapter import OptimizerAdapter
from foundry_sdk import UserTokenAuth, FoundryClient
import gurobipy as gp
import pandas as pd
import itertools as it
import datetime
import io
from pyspark.sql import types as T
import logging
from .our_model import GurobiModelWrapper
from .. import utils as U

capture = U.capture
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

PATH = "/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ADMM"
URL = "https://fujitsu-presales01.palantirfoundry.com/"
COORD_LOG_RID = "ri.foundry.main.dataset.92bbbe99-56bc-4e1f-ba5a-197bd0d27622"

TIME_LIMIT = datetime.timedelta(minutes=30)
TOKEN_SERVER_BUDGET_FRACTION = 0.5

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

def write_empty_log(ctx, df_out):
    df_out.write_dataframe(ctx.spark_session.createDataFrame([], LOG_SCHEMA))


@external_systems(token_server=Source("ri.magritte..source.ee7abbf7-f83f-4132-93d6-8483bf0bc784"))
@transform(
    training_data_input=Input(f"{PATH[:-5]}/ss_training_data"),
    orders_log_out=Output(f"{PATH}/orders_log_2"),
    model_output=ModelOutput(f"{PATH}/orders_model"),
    foundry_token=Input(f"{PATH}/foundry_sdk_token"),
    run_id=Input(f"{PATH}/run_id"),
)
def compute(ctx,
            run_id,
            foundry_token,
            orders_log_out,
            training_data_input,
            model_output,
            token_server):
    """I/O only: read inputs & coord, optional debug sample, call calculate(), write single log row & publish."""
    # Run + auth + coord state
    run_value = str(run_id.dataframe().toPandas().iloc[0, 0])
    auth = UserTokenAuth(foundry_token.dataframe().toPandas().iloc[0, 0])
    F = FoundryClient(auth, URL).datasets.Dataset

    coord_df = pd.read_csv(io.BytesIO(F.read_table(COORD_LOG_RID, format="CSV")))
    assert not coord_df.empty, "coord_log is empty"
    coord_df["timestamp"] = pd.to_datetime(coord_df["timestamp"])
    latest = coord_df.sort_values(["run_id", "iter", "timestamp"]).iloc[-1]
    z_k, lam_k, rho_k = float(latest["z"]), float(latest["lam"]), float(latest["rho"])
    iter_k = int(latest["iter"])
    log.info(f"[orders] run_id={run_value} iter={iter_k} z={z_k:.3f} lam={lam_k:.3f} rho={rho_k:.3f}")

    # Training data
    training_df = training_data_input.dataframe().toPandas()
    assert not training_df.empty, "orders training_data is empty"

    # --- DEBUG SAMPLING (toggle) ---
    DEBUG_SAMPLE, SEED = True, 42
    if DEBUG_SAMPLE:
        # sample a handful of orders & items to keep the model tiny
        training_df = (training_df
                       .sample(20, random_state=SEED)
                       .sort_values("order_number", kind="stable"))
        # or: limit unique orders/items
        keep_orders = training_df["order_number"].dropna().astype(str).unique()[:20]
        training_df = training_df[training_df["order_number"].astype(str).isin(keep_orders)]

    # Incremental output
    orders_log_out = IncrementalTransformOutput(orders_log_out, mode="modify")

    # Calculate → returns a one-row pandas DF (matching LOG_SCHEMA)
    next_row_pdf = calculate(run_value, training_df, z_k, lam_k, rho_k, model_output, token_server)

    # Write (cast to Spark with schema for stability)
    orders_log_out.write_dataframe(ctx.spark_session.createDataFrame(next_row_pdf, schema=LOG_SCHEMA))
    log.info("[orders] appended log row")


def calculate(run_value: str,
              training_df: pd.DataFrame,
              z_k: float, lam_k: float, rho_k: float,
              model_output, token_server):
    """In-between: TokenServer loop + train + publish + build one-row log dataframe."""
    # TokenServer loop (with timeout)
    budget = TIME_LIMIT * TOKEN_SERVER_BUDGET_FRACTION
    params = {"TokenServer": token_server.get_secret("Url"),
              "ServerPassword": token_server.get_secret("Password")}
    t0 = datetime.datetime.utcnow()
    attempt = 0
    env = None
    while True:
        attempt += 1
        try:
            log.info(f"[orders] TokenServer attempt {attempt}")
            env = gp.Env(params=params); env.start()
            break
        except Exception as ex:
            if (datetime.datetime.utcnow() - t0) > budget:
                raise RuntimeError("TokenServer Timeout.") from ex

    # Train
    with capture(log):
        model, y_ord_value = train_model(env, training_df, z_k, lam_k, rho_k)

    log.info(f"[orders] y_ord={float(y_ord_value):.3f}, gap={abs(float(y_ord_value) - z_k):.3f}")

    # Minimal experiment publish
    exp = model_output.create_experiment(name="orders_metrics", error_handler_type=ErrorHandlerType.WARN)
    exp.log_metrics({
        "run_id": run_value, "z": z_k, "lam": lam_k, "rho": rho_k,
        "y_ord": float(y_ord_value), "distance_from_z": abs(float(y_ord_value) - z_k),
    })

    # Optional model artifact (matrix extraction kept; cheap on small DF)
    pick_date = training_df.get("Pick_Date", training_df.get("pick_date")).max()
    matrix = U.create_sparsity_matrix(model)
    wrapped = GurobiModelWrapper(model, matrix, pick_date)
    model_output.publish(model_adapter=OptimizerAdapter(wrapped), experiment=exp)

    # Build single log row (pandas)
    next_row = pd.DataFrame([{
        "run_id": run_value,
        "iter": int(model.Params.IterationLimit or 0) if False else int(  # placeholder, keep iter in caller if desired
            coord_iter_from_model(model) if False else 0
        ),
        "y_emp": float("nan"),
        "y_ord": float(y_ord_value),
        "z": float(z_k),
        "lam": float(lam_k),
        "rho": float(rho_k),
        "r_pri": float(y_ord_value - z_k),
        "s_du": 0.0,
        "timestamp": datetime.datetime.utcnow(),
    }])

    # keep the external iter in compute; here just return the row
    next_row["iter"] = None  # compute sets the correct iter; avoid confusion here
    return next_row


def train_model(env, order_df: pd.DataFrame, z: float, lam: float, rho: float):
    """
    Orders subproblem (concise):
      - Variables: x[o,r] (assign order→picker), y[o,i,j,r] (route arcs), t/o, w/T timing vars (as in your draft).
      - Base objective: maximize Σ x[o,r].
      - Define y_ord := Σ w[o,r] as linear proxy for total demand hours/latency.
      - Augment objective with ADMM term:  -(ρ/2)*(y_ord - z)^2 - λ*(y_ord - z).
      - Return (model, y_ord value expression).
    """
    model = gp.Model("order_optimization", env=env)

    # Normalize columns used below (don’t over-cast beyond this)
    order_df = order_df.rename(columns={
        'Pick_Date': 'pick_date', 'Order_Date': 'order_date',
        'Employee_Name': 'employee_name', 'Employee_Id': 'employee_id',
        'Item_ID': 'item_id', 'Case_Weight': 'case_weight',
        'Order_Number': 'order_number', 'Area': 'area', 'Quantity_Invoiced': 'quantity_invoiced'
    })

    items = order_df["item_id"].dropna().unique().tolist()
    item_areas = order_df.groupby("item_id").agg({"area": "first"})
    item_areas.loc["depot"] = pd.Series({"area": "J"})
    nodes = list(items) + ["depot"]

    orders = order_df["order_number"].dropna().unique().tolist()
    pickers = order_df["employee_id"].dropna().unique().tolist()[:8]

    cap_picker = {r: 2500 for r in pickers}
    max_time = 60 * 60 * 12
    M = max_time / 12

    # Example arc travel times (lightweight); plug your util for real distances
    _distances = {
        ("J", "E"): 3.1, ("E", "G"): 3.5, ("E", "F"): 4.0, ("F", "HI"): 2.5, ("G", "HI"): 3.7,
        ("E", "D"): 5.3, ("E", "C"): 4.9, ("C", "B"): 4.1, ("D", "C"): 5.9, ("D", "B"): 7.8,
        ("E", "B"): 6.8, ("B", "A"): 3.6, ("J", "K"): 4.0, ("J", "L"): 6.0, ("L", "D"): 1.3,
        ("K", "D"): 1.3, ("E", "L"): 7.1, ("E", "K"): 4.8
    }
    loca = lambda i: item_areas.loc[i]["area"]
    arcs = list(it.product(nodes, nodes))
    arc_distances = {(i, j): _distances.get((loca(i), loca(j)), 0) * 20 + 30 for (i, j) in arcs}

    invoice_groups = order_df.groupby(["order_number", "item_id"]).agg({"quantity_invoiced": "sum"})
    add_depots = [(o, "depot") for o in orders]

    def order_items(o):
        return invoice_groups.loc[o, ...].index.to_list() + ["depot"]

    OIJR = [
        (o, i, j, r)
        for o in invoice_groups.index.levels[0]
        for i, j in it.permutations(order_items(o), 2)
        for r in pickers
    ]

    # Vars
    x = model.addVars(orders, pickers, vtype=gp.GRB.BINARY, name="x")
    y = model.addVars(OIJR, vtype=gp.GRB.BINARY, name="y")
    t = model.addVars(orders, nodes, pickers, vtype=gp.GRB.CONTINUOUS, name="t")
    w = model.addVars(orders, pickers, lb=0.0, vtype=gp.GRB.CONTINUOUS, name="w")
    Tvars = model.addVars(orders, pickers, vtype=gp.GRB.CONTINUOUS, name="T")

    # Base objective (maximize # assigned)
    base = gp.quicksum(x[o, r] for o in orders for r in pickers)

    # Constraints (concise copies of your structure)
    model.addConstrs((gp.quicksum(x[o, r] for r in pickers) <= 1 for o in orders), name="OrderAssignment")
    model.addConstrs((gp.quicksum(x[o, r] for o in orders) >= 1 for r in pickers), name="MinPickerUtil")
    model.addConstrs(
        (gp.quicksum(x[o, r] * q for q in invoice_groups.loc[o, "quantity_invoiced"].values) <= cap_picker[r]
         for r, o in it.product(pickers, orders)),
        name="PickerCapacity"
    )
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for i in order_items(o)) <= 1
         for (o, j), r in it.product(invoice_groups.index.values.tolist() + add_depots, pickers)),
        name="SingleVisit"
    )
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for j in items) == x[o, r]
         for o, r, i in it.product(orders, pickers, ["depot"])),
        name="StartAtDepot"
    )
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for i in items) == x[o, r]
         for o, r, j in it.product(orders, pickers, ["depot"])),
        name="EndAtDepot"
    )
    model.addConstrs((y.get((o, i, j, r), 0) <= x[o, r] for o, i, j, r in OIJR), name="OnlyVisitAssigned")
    model.addConstrs(
        ((gp.quicksum(y.get((o, i, j, r), 0) for j in order_items(o))
          == gp.quicksum(y.get((o, j, i, r), 0) for j in order_items(o)))
         for o, r in it.product(orders, pickers) for i in order_items(o)),
        name="FlowConservation"
    )
    model.addConstrs(
        (t[o, j, r] >= arc_distances[(i, j)] - M * (1 - y.get((o, i, j, r), 0))
         for (o, i, j, r) in OIJR if i == "depot"),
        name="FirstTimeLB"
    )
    model.addConstrs(
        (t[o, j, r] <= arc_distances[(i, j)] + M * (1 - y.get((o, i, j, r), 0))
         for (o, i, j, r) in OIJR if i == "depot"),
        name="FirstTimeUB"
    )
    model.addConstrs(
        (t[o, j, r] >= t[o, i, r] + arc_distances[(i, j)] - M * (1 - y.get((o, i, j, r), 0))
         for (o, i, j, r) in OIJR if i != "depot"),
        name="SeqTimeLB"
    )
    model.addConstrs(
        (t[o, j, r] <= t[o, i, r] + arc_distances[(i, j)] + M * (1 - y.get((o, i, j, r), 0))
         for (o, i, j, r) in OIJR if i != "depot"),
        name="SeqTimeUB"
    )
    model.addConstrs((Tvars[o, r] >= t[o, i, r] for (o, i), r in it.product(
        invoice_groups.index.values.tolist() + add_depots, pickers)), name="OrderDoneTime")
    model.addConstrs((gp.quicksum(w[o, r] for o in orders) <= max_time for r in pickers), name="MaxPickTime")
    model.addConstrs((w[o, r] <= Tvars[o, r] for o in orders for r in pickers))
    model.addConstrs((w[o, r] >= Tvars[o, r] - M * (1 - x.get((o, r), 0)) for o in orders for r in pickers))
    model.addConstrs((w[o, r] <= M * x[o, r] for o in orders for r in pickers))
    model.addConstrs((Tvars[o, r] <= M for o in orders for r in pickers))

    # ADMM: y_ord proxy + augmented term
    y_ord = gp.quicksum(w[o, r] for o in orders for r in pickers)
    q = -0.5 * rho * (y_ord * y_ord) + rho * z * y_ord
    lin = -lam * y_ord

    model.setObjective(base + q + lin, gp.GRB.MAXIMIZE)
    model.optimize()

    return model, y_ord.getValue()


# (optional) helper if you later want to derive iter from the model; left noop here
def coord_iter_from_model(_model):  # placeholder
    return 0
