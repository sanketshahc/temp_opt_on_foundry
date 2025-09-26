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


## Outdated, 
def add_metrics_decorator(metric_set: "MetricSet") -> Callable:
    """
    Decorator that adds metrics returned by a function to the provided MetricSet.

    The decorated function is expected to return a dictionary of metrics,
    where each key is a metric name and each value is its corresponding value.
    After the function executes, this decorator iterates over the dictionary
    and calls metric_set.add() for each metric.

    Args:
        metric_set ("MetricSet"): An instance of MetricSet used to store metrics.

    Returns:
        Callable: A decorator that wraps the target function.
    """
    def decorator(func: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            metrics = func(*args, **kwargs)
            for k, v in metrics.items():
                metric_set.add(name=k, value=v)
            return metrics
        return wrapper
    return decorator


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


def create_complete_distances(distances):
    """
    Compute complete pairwise distances between all unique locations using the Floyd-Warshall algorithm.

    This function takes an input dictionary of known distances between pairs of locations,
    and returns a new dictionary with distances between every pair of locations. It computes
    the shortest path distance for each pair using the Floyd-Warshall algorithm. If two locations
    are unreachable from one another (i.e. no path exists), a large finite distance of 999.9 is assigned.

    Args:
        distances (dict): A dictionary where the keys are tuples (loc1, loc2) representing a pair of locations,
                          and the values are the distances between these locations.

    Returns:
        dict: A dictionary with keys as tuples (i, j) for every pair of distinct locations and values
              as the shortest distance between i and j. Unreachable pairs are assigned a distance of 999.9.
    """
    # Get all unique locations
    locations = set()
    for loc1, loc2 in distances:
        locations.add(loc1)
        locations.add(loc2)
    locations = list(locations)

    # Create temporary matrix for Floyd-Warshall
    dist_matrix = {}
    for loc1 in locations:
        dist_matrix[loc1] = {}
        for loc2 in locations:
            if loc1 == loc2:
                dist_matrix[loc1][loc2] = 0
            elif (loc1, loc2) in distances:
                dist_matrix[loc1][loc2] = distances[(loc1, loc2)]
            elif (loc2, loc1) in distances:
                dist_matrix[loc1][loc2] = distances[(loc2, loc1)]
            else:
                dist_matrix[loc1][loc2] = float('inf')

    # Floyd-Warshall algorithm
    for k in locations:
        for i in locations:
            for j in locations:
                if dist_matrix[i][j] > dist_matrix[i][k] + dist_matrix[k][j]:
                    dist_matrix[i][j] = dist_matrix[i][k] + dist_matrix[k][j]

    # Convert back to original format
    complete_distances = {}
    for i in locations:
        for j in locations:
            if i != j:  # Skip self-connections
                if dist_matrix[i][j] == float('inf'):
                    # Assign a large but finite distance for unreachable pairs
                    complete_distances[(i, j)] = 999.9
                else:
                    complete_distances[(i, j)] = dist_matrix[i][j]

    return complete_distances

