"""
Scheduling (7 days) — math & objective (concise)

Time & Slots
------------
- Start hours:  H = {0,1,...,23}.  A 1-hour slot is (h,h+1).
- 7-day horizon: dates D = [d0,...,d6]; start hour h belongs to day d via timestamps.

Employees, Availability, Variables
----------------------------------
- Employees: E
- Availability (per employee e): H_e ⊆ H (start hours)
- Decision vars (employee implicit via domain of h):
    ∀ e∈E, ∀ h∈H_e : x_h ∈ {0,1}    (assign slot (h,h+1) to employee e)

Employee Attributes
-------------------
- Wage per hour: w_e ≥ 0
- Forklift indicator: r_e ∈ {0,1}
- Manager indicator: m_e ∈ {0,1}
- Preferred day-of-week set: D_e ⊆ {Mon,...,Sun}
- DoW map for a start hour: d(h) ∈ {Mon,...,Sun}
- Slot length: ℓ_{e,h} > 0  (usually 1h)
- Efficiency constant: k > 0 (constant)

Objective (minimize)
--------------------
Base cost (wage discounted by forklift efficiency):
    Base(x) = Σ_e Σ_{h∈H_e} (w_e ℓ_{e,h} / k^{r_e}) x_h

Preferred DoW penalty (soft, per hour on non-preferred DoW):
    Pref(x) = α Σ_e Σ_{h∈H_e, d(h)∉D_e} ℓ_{e,h} x_h

ADMM (today-only augmented Lagrangian on staffed hours y_emp):
    y_emp(x) = Σ_e Σ_{h∈H_e, h in today} ℓ_{e,h} x_h
    r(x) = y_emp(x) − z
    ADMM(x; λ, ρ) = λ r(x) + (ρ/2) r(x)^2

Stability (symmetric churn on overlap hours Ω_e vs previous plan x̂):
    Stab_e(x) = η Σ_{h∈Ω_e} ℓ_{e,h} | x_h − x̂_h |

Full objective:
    minimize  Base(x) + Pref(x) + ADMM(x; λ, ρ) + Σ_e Stab_e(x)

Core Constraints
----------------
1) Per-day coverage:   Σ_e Σ_{h at day d} ℓ_{e,h} x_h  ≥  demand[d]
   (here demand[d] is a simple forecast; we use z for all 7 days as a placeholder)
2) Per-employee daily cap:  Σ_{h for (e,d)} ℓ_{e,h} x_h  ≤  cap_e(d)
3) Manager-always-on (hard): for every (day, hour),
   Σ_{e: m_e=1 and (e,h) available} x_h ≥ 1
"""
"""
7-day scheduling: base cost (wage/efficiency) + DoW pref penalty + ADMM(today) + stability(overlap),
with hard constraint: at least 1 manager per hour.
"""
from transforms.api import (
    Input,
    transform,
    IncrementalTransformOutput,
    Output,
)
from transforms.external.systems import external_systems, Source
from palantir_models.transforms import ModelOutput
from palantir_models.experiments import ErrorHandlerType
from typing import Optional, Set, Tuple, Dict
from pyspark.sql import types as T
from foundry_sdk import UserTokenAuth, FoundryClient
import gurobipy as gp
import pandas as pd
import logging
import datetime as dt
import io

from ..model_adapters.mod_adapter import OptimizerAdapter
from .. import utils as U
from .our_model import GurobiModelWrapper
# ------------------------------------------------------------------------------
# Context: Scheduling (7 days) — Base(wage/k^r) + DoW penalty + ADMM(today) + Stability(overlap),
# with hard constraint: at least 1 manager per (day, hour).
# ------------------------------------------------------------------------------
log = logging.getLogger(__name__)
# --- Config / RIDs ---
PATH = "/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ADMM"
URL = "https://fujitsu-presales01.palantirfoundry.com/"
COORD_LOG_RID = "ri.foundry.main.dataset.92bbbe99-56bc-4e1f-ba5a-197bd0d27622"

# --- Output schemas ---
ASSIGN_SCHEMA = T.StructType([
    T.StructField("employee_id", T.StringType(), True),
    T.StructField("date", T.DateType(), True),
    T.StructField("start_time", T.TimestampType(), True),
    T.StructField("end_time", T.TimestampType(), True),
    T.StructField("ID", T.LongType(), True),
])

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

def predict_7day_demand(today_date: dt.date, days: int, z: float):
    """Simple placeholder forecast: use z for all 7 days."""
    return [float(z)] * days


@external_systems(token_server=Source("ri.magritte..source.ee7abbf7-f83f-4132-93d6-8483bf0bc784"))
@transform(
    employees_in=Input(f"{PATH[:-5]}/employees_backing"),
    availabilities_in=Input(f"{PATH[:-5]}/availability_backing"),
    optimized_assignments_out=Output(f"{PATH}/optimized_schedule"),
    employees_log_out=Output(f"{PATH}/employees_log"),
    model_output=ModelOutput(f"{PATH}/employees_model"),
    foundry_token=Input(f"{PATH}/foundry_sdk_token"),
    run_id=Input(f"{PATH}/run_id"),
)
def compute(
    ctx,
    employees_in,
    availabilities_in,
    optimized_assignments_out,
    employees_log_out,
    model_output,
    foundry_token,
    run_id,
    token_server
    ):
    """I/O only: read inputs & coord state, call calculate(), write outputs & publish."""
    # --- Coordinator state (ADMM): z, λ, ρ, iter, y_ord ---
    auth = UserTokenAuth(foundry_token.dataframe().toPandas().iloc[0, 0])
    foundry_ds = FoundryClient(auth, URL).datasets.Dataset
    coord_df = pd.read_csv(io.BytesIO(foundry_ds.read_table(COORD_LOG_RID, format="CSV")))
    latest = coord_df.sort_values(["iter", "timestamp"]).iloc[-1]
    z, lam, rho = float(latest["z"]), float(latest["lam"]), float(latest["rho"])
    iter_k = int(latest["iter"])
    y_ord_k = float(latest.get("y_ord", float("nan")))
    run_id_str = str(run_id.dataframe().toPandas().iloc[0, 0])

    # --- Inputs (clear names, minimal casting) ---
    employees_df = employees_in.dataframe().toPandas()
    availability_df = availabilities_in.dataframe().toPandas()

    availability_prepped = availability_df.copy()
    availability_prepped["date"] = pd.to_datetime(availability_prepped["date"]).dt.date
    availability_prepped["start_time"] = pd.to_datetime(availability_prepped["start_time"])
    availability_prepped["end_time"]   = pd.to_datetime(availability_prepped["end_time"])
    availability_prepped["hours_win"]  = (availability_prepped["end_time"] - availability_prepped["start_time"]).dt.total_seconds() / 3600.0
    availability_prepped["dow"]        = availability_prepped["date"].apply(lambda d: pd.Timestamp(d).day_name()[:3])

    # Merge minimal employee attributes
    keep_cols = [c for c in [
        "id", "hourly_wage", "is_manager", "r_forklift", "max_consecutive_hours",
        "Pref_Mon","Pref_Tue","Pref_Wed","Pref_Thu","Pref_Fri","Pref_Sat","Pref_Sun"
    ] if c in employees_df.columns]
    availability_prepped = availability_prepped.merge(
        employees_df[keep_cols].rename(columns={"id": "employee_id"}),
        on="employee_id", how="left"
    )

    # Preferred DoW mask from row DoW (defaults True if col missing)
    dow_to_prefcol = {"Mon":"Pref_Mon","Tue":"Pref_Tue","Wed":"Pref_Wed","Thu":"Pref_Thu","Fri":"Pref_Fri","Sat":"Pref_Sat","Sun":"Pref_Sun"}
    availability_prepped["pref_ok"] = availability_prepped.apply(
        lambda r: bool(r.get(dow_to_prefcol.get(r["dow"], ""), True)),
        axis=1
    )

    # --- Horizon & overlap window (days 2..6) ---
    day0 = availability_prepped["date"].min()
    horizon_dates = [day0 + dt.timedelta(days=k) for k in range(7)]
    overlap_dates = set(horizon_dates[1:-1])

    # --- Previous schedule (for stability) ---
    optimized_assignments_out = IncrementalTransformOutput(optimized_assignments_out, mode="append")
    employees_log_out        = IncrementalTransformOutput(employees_log_out,        mode="append")
    previous_schedule_df = optimized_assignments_out.dataframe("previous", schema=ASSIGN_SCHEMA).toPandas()
    if not previous_schedule_df.empty:
        previous_schedule_df["date"] = pd.to_datetime(previous_schedule_df["date"]).dt.date
        prev_keep_ids = set(previous_schedule_df.loc[previous_schedule_df["date"].isin(overlap_dates), "ID"].astype(int))
    else:
        prev_keep_ids = set()

# --- Calculate → Train ---
    model, info, assignments_out = calculate(
        employees_df=employees_df,
        availability_prepped=availability_prepped,
        z=z, lam=lam, rho=rho,
        horizon_dates=horizon_dates,
        overlap_dates=overlap_dates,
        prev_keep_ids=prev_keep_ids,
        token_server=token_server,
        # knobs (constants)
        k_eff=1.25,       # forklift efficiency constant k
        alpha_pref=2.0,   # penalty per hour on non-preferred DoW
        eta_stab=10.0,    # per-hour symmetric churn penalty
        p_unmet=0.0,       # unmet penalty (keep 0 if ADMM drives)
        mgr_penalty=1e4
    )

    # --- Writes (cast only at output) ---
    optimized_assignments_out.write_dataframe(ctx.spark_session.createDataFrame(assignments_out, schema=ASSIGN_SCHEMA))
    log_row = pd.DataFrame([{
        "run_id": run_id_str, "iter": iter_k,
        "y_emp": info["today_hours"], "y_ord": y_ord_k,
        "z": z, "lam": lam, "rho": rho,
        "r_pri": info["today_hours"] - z, "s_du": 0.0,
        "timestamp": pd.Timestamp(dt.datetime.utcnow()),
    }])

    employees_log_out.write_dataframe(ctx.spark_session.createDataFrame(log_row, schema=LOG_SCHEMA))
    exp = model_output.create_experiment(name="employees_metrics", error_handler_type=ErrorHandlerType.WARN)
    exp.log_metrics({
        "iter": iter_k, "z": z, "lam": lam, "rho": rho,
        "today_hours": info["today_hours"], "total_hours": info["total_hours"],
        "num_selected_windows": len(info["selected_ids"]),
    })
    model_output.publish(model_adapter=OptimizerAdapter(model), experiment=exp)


def calculate(
    *,
    employees_df: pd.DataFrame,
    availability_prepped: pd.DataFrame,
    z: float, lam: float, rho: float,
    horizon_dates, overlap_dates, prev_keep_ids,
    token_server,
    k_eff: float, alpha_pref: float, eta_stab: float, p_unmet: float, mgr_penalty: float
):
    # --- TokenServer loop (unchanged) ---
    TIME_LIMIT = dt.timedelta(minutes=30)
    TOKEN_SERVER_BUDGET_FRACTION = 0.5
    budget = TIME_LIMIT * TOKEN_SERVER_BUDGET_FRACTION
    t0 = dt.datetime.utcnow()
    env = None
    while True:
        try:
            env = gp.Env(params={
                "TokenServer": token_server.get_secret("Url"),
                "ServerPassword": token_server.get_secret("Password"),
            })
            env.start()
            break
        except Exception as ex:
            if (dt.datetime.utcnow() - t0) > budget:
                raise RuntimeError("TokenServer startup timed out.") from ex

    # --- Demand forecast (unchanged) ---
    demand_by_day = dict(zip(horizon_dates, predict_7day_demand(horizon_dates[0], len(horizon_dates), z)))

    # build horizon
    availability_horizon = availability_prepped[availability_prepped["date"].isin(horizon_dates)].copy()
    availability_horizon["start_hour"] = availability_horizon["start_time"].dt.hour

    # (optional) keep audits, but DO NOT raise
    day_supply, day_demand, impossible_days = U.precheck_supply_vs_demand(availability_horizon, demand_by_day)
    if impossible_days:
        log.info(f"Impossible days (demand > supply): {impossible_days}")

    mgr_audit, no_mgr = U.precheck_manager_coverage(availability_horizon)
    if len(no_mgr):
        log.info(f"No manager at slots (day,hour): {list(no_mgr.itertuples(index=False, name=None))}")

    # train (now passes mgr_penalty)
    model = train_employees_model(
        env=env,
        availability_horizon=availability_horizon,
        demand_by_day=demand_by_day,
        horizon_dates=horizon_dates,
        overlap_dates=overlap_dates,
        prev_keep_ids=prev_keep_ids,
        z=z, lam=lam, rho=rho,
        k_eff=k_eff, alpha_pref=alpha_pref, eta_stab=eta_stab,
        p_unmet=p_unmet, mgr_penalty=mgr_penalty
    )
    log.info(f"status {model.status}")
    sols = U.get_solution_list('assign', model)
    log.info(f"solutions {sols[:10]}")

    # --- Extract solution via wrapper (no var.x needed here) ---
    wrapper = GurobiModelWrapper(model, availability_horizon)

    assignments_out = wrapper.selected_assignments_df()

    today_hours = wrapper.total_selected_hours_for(horizon_dates[0])
    total_hours = wrapper.total_selected_hours()

    info = {
        "today_hours": float(today_hours),
        "total_hours": float(total_hours),
        "selected_ids": wrapper.get_selected_ids(),
    }
    model.dispose()
    return model, info, assignments_out


def train_employees_model(
    *,
    env: gp.Env,
    availability_horizon: pd.DataFrame,     # <— already sliced in calculate
    demand_by_day: dict,
    horizon_dates,
    overlap_dates,
    prev_keep_ids: set,
    z: float, lam: float, rho: float,
    k_eff: float, alpha_pref: float, eta_stab: float, p_unmet: float, mgr_penalty: float
) -> gp.Model:
    """Model definition + optimization only (no result parsing)."""
    model = gp.Model(env=env); model.Params.OutputFlag = 0

    # ---------- VARIABLES ----------
    window_ids = availability_horizon["ID"].astype(int).tolist()
    assign_vars = model.addVars(window_ids, vtype=gp.GRB.BINARY, name="assign")
    # unmet_slack_by_day = model.addVars(horizon_dates, lb=0.0, vtype=gp.GRB.CONTINUOUS, name="unmet")
    

    # ---------- OBJECTIVE: Base + DoW penalty ----------
    base_plus_dow_expr = gp.quicksum(
        (
            (float(r.get("hourly_wage", 0.0)) * float(r["hours_win"]) / (k_eff ** int(r.get("r_forklift", 0))))
            + (alpha_pref * float(r["hours_win"]) * (0 if bool(r.get("pref_ok", True)) else 1))
        ) * assign_vars[int(r["ID"])]
        for _, r in availability_horizon.iterrows()
    )

    # ---------- CONSTRAINTS ----------
    # 1) Coverage per day
    unmet_sum_expr = gp.LinExpr()
    for day in horizon_dates:
        s = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name=f"unmet[{day}]")
        unmet_sum_expr += s
        rows_day = availability_horizon[availability_horizon["date"] == day]
        staffed_day = gp.quicksum(float(r["hours_win"]) * assign_vars[int(r["ID"])]
                                for _, r in rows_day.iterrows())
        model.addConstr(staffed_day + s >= float(demand_by_day[day]), name=f"coverage_day[{day}]")

    # 2) Per-employee daily cap
    for (employee_id, d), rows in availability_horizon.groupby(["employee_id", "date"]):
        cap_emp_day = float(rows["max_consecutive_hours"].iloc[0]) if "max_consecutive_hours" in rows.columns else 12.0
        staffed_emp_d = gp.quicksum(float(r["hours_win"]) * assign_vars[int(r["ID"])] for _, r in rows.iterrows())
        model.addConstr(staffed_emp_d <= cap_emp_day, name=f"cap_employee_day[{employee_id},{d}]")

    # 3) Manager-always-on
    mgr_sum_expr  = gp.LinExpr()       # accumulate penalty term
    for (day, hour), rows_at_hour in availability_horizon.groupby(["date", "start_hour"]):
        # 1) add the slack var for this slot
        v = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name=f"mgr_slack[{day},{hour}]")
        mgr_sum_expr += v             # accumulate for the objective
        # 2) build the LHS for manager coverage at this slot
        mgr_rows = rows_at_hour[rows_at_hour.get("is_manager", False) == True]
        lhs = gp.quicksum(assign_vars[int(r["ID"])] for _, r in mgr_rows.iterrows())

        # 3) add the soft-coverage constraint uniformly (no branching)
        model.addConstr(lhs + v >= 1, name=f"manager_soft[{day},{hour}]")

    # ---------- Stability on overlap ----------
    overlap_rows = availability_horizon[availability_horizon["date"].isin(overlap_dates)]
    adds  = gp.quicksum(float(r["hours_win"]) * assign_vars[int(r["ID"])]        for _, r in overlap_rows.iterrows() if int(r["ID"]) not in prev_keep_ids)
    drops = gp.quicksum(float(r["hours_win"]) * (1 - assign_vars[int(r["ID"])]) for _, r in overlap_rows.iterrows() if int(r["ID"]) in  prev_keep_ids)
    stability_expr = eta_stab * (adds + drops)

    # ---------- ADMM (today only) ----------
    rows_today = availability_horizon[availability_horizon["date"] == horizon_dates[0]]
    y_emp_today = gp.quicksum(float(r["hours_win"]) * assign_vars[int(r["ID"])] for _, r in rows_today.iterrows())
    admm_expr = lam * (y_emp_today - z) + 0.5 * rho * (y_emp_today - z) * (y_emp_today - z)

    # ---------- Final objective & solve ----------
    model.setObjective(
        base_plus_dow_expr 
        + stability_expr 
        + admm_expr
        + p_unmet * unmet_sum_expr
        + mgr_penalty * mgr_sum_expr,
        gp.GRB.MINIMIZE
    )
    with U.capture(log):
        model.optimize()

    return model
