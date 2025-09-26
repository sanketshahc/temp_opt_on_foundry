import io
import sys
import gurobipy as gp
import functools
from typing import Callable, Any, Dict, Union
from foundry_ml_metrics import MetricSet
from scipy.sparse import coo_matrix
import pandas as pd
from matplotlib import pyplot as plt
from contextlib import contextmanager

def get_var_list(prefix,mod): return [v for v in mod.getVars() if v.varName.startswith(prefix)]

def get_single_var_indices(var): return var.varName[var.varName.find('[') + 1 : -1].split(',')

def get_full_list(prefix,mod): return [tuple(get_single_var_indices(v)+[v.x,]) for v in get_var_list(prefix,mod)]

def get_solution_list(prefix,mod): return [tuple(get_single_var_indices(v)) for v in get_var_list(prefix,mod) if v.x]

def precheck_supply_vs_demand(availability_horizon: pd.DataFrame, demand_by_day: dict):
    # total available hours per day
    day_supply = (
        availability_horizon.groupby("date")["hours_win"].sum().astype(float)
        .reindex(demand_by_day.keys(), fill_value=0.0)
    )
    day_demand = pd.Series(demand_by_day, dtype=float)
    # flag days where demand exceeds total supply
    impossible_days = (day_demand > day_supply).index[day_demand > day_supply].tolist()
    return day_supply, day_demand, impossible_days

def precheck_manager_coverage(availability_horizon: pd.DataFrame):
    # count managers per (date, hour)
    df = availability_horizon.copy()
    df["start_hour"] = df["start_time"].dt.hour
    mgr_counts = (
        df[df.get("is_manager", False) == True]
        .groupby(["date","start_hour"]).size().rename("mgr_count")
        .reset_index()
    )
    # all slots that appear (date,hour)
    all_slots = df.groupby(["date","start_hour"]).size().reset_index().drop(columns=0)
    audit = all_slots.merge(mgr_counts, on=["date","start_hour"], how="left").fillna({"mgr_count":0})
    no_mgr_slots = audit[audit["mgr_count"] == 0]
    return audit, no_mgr_slots

def precheck_employee_caps(availability_horizon: pd.DataFrame):
    # per-employee/day available hours vs cap; if total available < cap it's fine,
    # if cap <  available you can still satisfy (cap is an upper bound), but for debugging
    # we also want to see employees with *zero* availability.
    per_emp_day_hours = availability_horizon.groupby(["employee_id","date"])["hours_win"].sum()
    zero_avail = per_emp_day_hours[per_emp_day_hours <= 0].reset_index()
    return per_emp_day_hours, zero_avail


def plot_sparsity_matrix(matrix): #must be coo_matrix
    fig, ax = plt.subplots()
    ax.spy(matrix, markersize=5) # special sparase plot for coo matrix
    ax.lines[0].set_color('green')
    ax.set_title("Sparsity Matrix")
    ax.set_xlabel("Constraints")
    ax.set_ylabel("Variables")
    ax.tick_params(bottom=False, left=False, top=False,labeltop=False,labelleft=False)
    return fig


def compute_lp_distance(model: gp.Model):
    """
    Given a Gurobi model that’s been optimized as an integer program,
    returns a tuple (lp_obj, int_obj, abs_gap, pct_gap).
    """
    int_obj = model.ObjVal
    lp_relax = model.copy()
    for v in lp_relax.getVars():
        if v.VType in (gp.GRB.BINARY, gp.GRB.INTEGER):
            v.VType = gp.GRB.CONTINUOUS
    lp_relax.update()
    lp_relax.Params.OutputFlag = 0
    lp_relax.optimize()
    lp_obj = lp_relax.ObjVal
    abs_gap = lp_obj - int_obj
    pct_gap = abs_gap / lp_obj if lp_obj != 0 else 0.0
    return {
        "LP Objective":lp_obj, 
        "MIP Objective": int_obj, 
        "Absolute Gap":abs_gap,
        "Percent Gap": pct_gap
    }



@contextmanager
def capture(log):
    old, buf = sys.stdout, io.StringIO()
    sys.stdout = buf
    try:
        yield
    except Exception:
        log.error(buf.getvalue())
        raise
    finally:
        sys.stdout = old
        log.info(buf.getvalue())


def general_model_descriptors(model: gp.Model) -> Dict[str, Any]:
    """
    Returns a dictionary of general descriptors and metrics for a Gurobi model.

    This function captures the output of `model.printStats()` by temporarily redirecting
    stdout to an in-memory buffer. It then parses the resulting output into a dictionary,
    while also including key model attributes such as status, number of variables, number
    of constraints, and number of nonzeros.

    Args:
        model (gp.Model): A Gurobi model instance.

    Returns:
        Dict[str, Any]: A dictionary containing general model metrics.
            Keys include "Model Status", "Number of variables", "Number of constraints",
            "Number of nonzeros", and any additional metrics parsed from the printed stats.
    """
    output_buffer = io.StringIO()
    _temp = sys.stdout
    sys.stdout = output_buffer
    model.printStats()
    val = output_buffer.getvalue()
    sys.stdout = _temp

    ret: Dict[str, Any] = dict()
    lines = val.splitlines()

    # Add basic model metrics
    ret.update({
        "Model Status": model.Status,
        "Number of variables": model.NumVars,
        "Number of constraints": model.NumConstrs,
        "Number of nonzeros": model.NumNZs,
    })

    # Parse additional metrics from the printed stats
    for i, line in enumerate(reversed(lines)):
        pair = line.split(":")
        if len(pair) == 1:
            # If there is no colon, append the line to the previous line.
            lines[i - 1] += line
            continue
        label = pair[0].strip()
        value = pair[1].strip()
        if value == "":
            continue
        # If value is a list, additional parsing might be required.
        if isinstance(value, list):
            # TODO: parse string with regex and assign value accordingly.
            for j, v in enumerate(value):
                try:
                    ret[label + str(j)] = float(v)
                except Exception as e:
                    pass
                    # log.info(("failed to add list metric as float:", e))
            continue
        try:
            ret[label] = float(value)
        except Exception as e:
            pass
            # log.info(("failed to add metric as float:", e))

    return ret


def create_sparsity_matrix(model: gp.Model) -> coo_matrix:
    """
    Creates a sparse matrix representation of a Gurobi model's constraint-variable coefficients.

    This function iterates over each constraint in the model, extracts the nonzero coefficients
    from the constraint's row expression, and builds a scipy.sparse.coo_matrix where:
      - Rows correspond to constraints.
      - Columns correspond to variables.
      - The matrix entries are the nonzero coefficients of the constraints.

    Args:
        model (gp.Model): A Gurobi model instance.

    Returns:
        coo_matrix: A sparse matrix (in COO format) representing the constraint-variable coefficient
                    matrix of the model, including only nonzero entries.
    """
    rows = model.NumConstrs
    cols = model.NumVars
    data = []
    row_indices = []
    col_indices = []
    
    # Loop over all constraints
    for i, constr in enumerate(model.getConstrs()):
        expr = model.getRow(constr)
        for j in range(expr.size()):
            coeff = expr.getCoeff(j)
            if coeff != 0:
                var_index = expr.getVar(j).index
                data.append(coeff)
                row_indices.append(i)
                col_indices.append(var_index)
    
    return coo_matrix((data, (row_indices, col_indices)), shape=(rows, cols))

