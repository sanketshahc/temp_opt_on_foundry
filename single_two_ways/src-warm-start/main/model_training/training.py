import itertools as it
import gurobipy as gp
import pandas as pd
from main.model_adapters.mod_adapter import OptimizerAdapter
from palantir_models.transforms import ModelOutput
import datetime
from .distances import distances
from transforms.api import Input, transform, Output, configure
from transforms.external.systems import EgressPolicy, Credential, ExportControl, use_external_systems
import sys
import io
import logging

# configuration

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)
time_limit = datetime.timedelta(minutes=30) # tokenserver limit is 10% of this


@use_external_systems(
    egress = EgressPolicy("ri.resource-policy-manager.global.network-egress-policy.ab6a7a4f-37a4-4851-9d94-9aba20089423"),
    creds = Credential("ri.credential..credential.bb978d9e-7690-4aba-a7a2-f838b8c43f19"),
    export = ExportControl(markings=["e0b7045b-f3e9-4cdb-a0a0-95f8003260e3"])
)
@configure(["DRIVER_MEMORY_OVERHEAD_EXTRA_EXTRA_LARGE", "DRIVER_CORES_EXTRA_LARGE"], allowed_run_duration=time_limit)
@transform(
    report_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/model_records"),
    training_data_input=Input("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/training_data"),
    model_adapter_output=ModelOutput("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/LascoPaper/optimization"),
    ## TODO bring in materialized dataset of the schedule.....
)
def compute(training_data_input, model_adapter_output, egress, export, report_out, creds):
    training_df = training_data_input.dataframe().toPandas() # Input class pandas method not working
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
                log.info("TokenServer Timeout...aborting")
                break

    env.start()
    with gp.Model("Warehouse Model", env=env) as model:
        model.Params.TimeLimit = time_limit.total_seconds()
        # raise Exception ("Stop")
        optimized_model, report = train_model(model, training_df)
        ts = datetime.datetime.now().timestamp()
        fs = report_out.filesystem() 
        with fs.open(f"record_{ts}.txt","w",encoding="utf-8") as p: 
            p.write(env.__repr__()+"\n")
            p.write(model.__repr__()+"\n")
            p.write(report)
            p.writelines([
                f"Number of variables: {model.NumVars}",
                f"Number of constraints: {model.NumConstrs}",
                f"Model Status:{model.status}",
                f"Optimization time : {model.Runtime} seconds",
                f"Number of branch-and-bound nodes: {model.NodeCount}"
                ])
        
        model_adapter = OptimizerAdapter(optimized_model) # Wrap the trained model in a ModelAdapter
        model_adapter_output.publish(model_adapter=model_adapter) # Publish and write the trained model to Foundry

    return compute


def train_model(model, order_df):
    ## Make Item-Location-Weights
    items = order_df["ITEM_ID"].unique().tolist()  # unique item descr
    item_locations_weights = order_df.groupby("ITEM_ID").agg({"Area": "first", "case_weight": "first"})
    item_locations_weights.loc["depot"] = pd.Series({"Area": "J", "case_weight": 0})

    ## Make lists of relevant sets
    nodes = item_locations_weights.index.to_list()
    orders = order_df.ORDER_NUMBER.unique().tolist()
    
    pickers = order_df["employee_id"].sample(10).unique().tolist()
    ## TODO: Shold be retrieved frmo schedule object

    ## Limits
    Cap_picker = {r: 2500 for r in pickers}  # capacity of each pickertweak
    Max_time = 60 * 60 * 16  # max available time

    ## Convert Distances to Time
    arcs = [item for item in it.product(nodes, nodes)]
    loca = lambda a: item_locations_weights.loc[a]["Area"]
    arc_distances = {(i, j): distances.get((loca(i), loca(j)), 0) * 20 + 30 for (i, j) in arcs}

    ## Group by Order, calc total weights. NOTE: ALL WEIGHTS ARE NOT PRESENT!
    invoice_groups = order_df.groupby(["ORDER_NUMBER", "ITEM_ID"]).agg({"QUANTITY_INVOICED": "sum"})

    ## Weights Calculation not needed
    # all_order_items = invoice_groups.index.get_level_values(1)
    # all_order_items_weights = item_locations_weights["case_weight"].reindex(all_order_items) # esentially a right join on an index
    # invoice_groups["WEIGHTS"] = (
    #     invoice_groups["QUANTITY_INVOICED"] * all_order_items_weights.values
    #     )  # effectively removes the depot line from set, note.
    ##

    ## Combinations
    order_items = lambda o: invoice_groups.loc[o, ...].index.to_list() + ["depot"]
    add_depots = [(o, "depot") for o in orders]
    OIJR = [
        (o, i, j, r) 
        for o in invoice_groups.index.levels[0] 
        for i, j in it.permutations(order_items(o), 2) 
        for r in pickers
        ]

    ## Make Model, Add Vars
    x = model.addVars(
        orders, pickers, vtype=gp.GRB.BINARY, name="x"
        )  # if an order is assigned to a picker
    y = model.addVars(
        OIJR, vtype=gp.GRB.BINARY, name="y"
        )  # if an item is picked before another in an order by a picker
    t = model.addVars(
        orders, nodes, pickers, vtype=gp.GRB.CONTINUOUS, name="t"
        )  # time of model an item in an order by a picker
    T = model.addVars(
        orders, pickers, vtype=gp.GRB.CONTINUOUS, name="T"
        )  # completion time of an order by a picker
    # MS = model.addVars(pickers, vtype = gp.GRB.CONTINUOUS, name = 'MS')  # makespan of a picker
    model.modelSense = gp.GRB.MAXIMIZE
    model.setObjective(
        gp.quicksum(x[o, r] for o in orders for r in pickers)
        )

    # Constraint set (2): Each order can be assigned to at most one picker
    log.info("Adding Constraint (2)")
    model.addConstrs(
        (gp.quicksum(x[o, r] for r in pickers) <= 1 for o in orders),
        name = "OrderAssignment"
    )

    # Constraint set (3): Maximum load capacity per picker
    log.info("Adding Constraint (3)")
    model.addConstrs(
        (gp.quicksum(x[o, r] * i for i in invoice_groups.loc[o, "QUANTITY_INVOICED"].values) <= Cap_picker[r]
        for r, o in it.product(pickers, orders)),
        name = "PickerCapacity"
    )

    # Constraint set (4): Limit visits to each storage location to at most once per order
    log.info("Adding Constraint (4)")
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for i in order_items(o)) <= 1
        for (o, j), r in it.product(invoice_groups.index.values.tolist() + add_depots, pickers)),
        name = "SingleVisit"
    )

    # Constraint sets (5) and (6): Picking tour starts at depot
    log.info("Adding Constraint (5)")
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for j in items) == x[o, r]
        for o, r, i in it.product(
            orders,
            pickers,
            ["depot",]
            )),
        name = "StartAtDepot"
    )

    # Picking tour ends at depot
    log.info("Adding Constraint (6)")
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for i in items) == x[o, r]
        for o, r, j in it.product(
            orders,
            pickers,
            ["depot",]
            )),
        name = "EndAtDepot"
    )

    # Constraint set (7): Visit all storage locations of items on assigned orders
    log.info("Adding Constraint (7)")
    model.addConstrs(
        (x[o, r] <= gp.quicksum(y.get((o, i, j, r), 0) for i in order_items(o))
        for (o, j), r in it.product(invoice_groups.index.values, pickers)),
        name = "VisitAllItems"
    )

    # Constraint set (8): Only visit storage locations of items on assigned orders
    log.info("Adding Constraint (8)")
    model.addConstrs(
        (y.get((o, i, j, r), 0) <= x[o, r] for o, i, j, r in OIJR),
        name = "OnlyVisitAssignedItems"
    )

    # Constraint set (9): Flow conservation - if a picker enters a node, they must exit it
    log.info("Adding Constraint (9)")
    model.addConstrs(
        ((gp.quicksum(y.get((o, i, j, r), 0) for j in order_items(o))
        == gp.quicksum(y.get((o, j, i, r), 0) for j in order_items(o)))
        for o, r in it.product(orders, pickers)
        for i in order_items(o)),
        name = "FlowConservation"
    )

    # Constraint sets (11) and (12): Calculate time at first storage location
    log.info("Adding Constraint (11-12)")
    model.addConstrs(
        (t[o, j, r] >= arc_distances[(i, j)] - 999999 * (1 - y.get((o, i, j, r), 0))
        for (o, i, j, r) in OIJR
        if i == "depot"),
        name = "FirstLocationTime"
    )

    # Constraint sets (13) and (14): Subtour elimination and travel time calculation
    log.info("Adding Constraint (13-14)")
    model.addConstrs(
        (t[o, j, r] >= t[o, i, r] + arc_distances[(i, j)] - 999999 * (1 - y.get((o, i, j, r), 0))
        for (o, i, j, r) in OIJR
        if i != "depot"),
        name = "SubtourElimination"
    )

    # Constraint sets related to (18): Total makespan calculation
    log.info("Adding Constraint (18)")
    model.addConstrs(
        (T[o, r] >= t[o, i, r] for (o, i), r in it.product(invoice_groups.index.values.tolist() + add_depots, pickers)),
        name = "OrderCompletionTime"
    )

    # Constraint set (19): Total time limit per picker
    log.info("Adding Constraint (19)")
    model.addConstrs(
        (gp.quicksum(T[o, r] * x[o,r] for o in orders) <= Max_time for r in pickers),
        name = "MaxPickingTime"
    )

    # Additional constraint: Every picker must have at least 1 order
    model.addConstrs(
        (gp.quicksum(x[o, r] for o in orders) >= 1 for r in pickers),
        name = "MinimumPickerUtilization"
    ) 

    _temp = sys.stdout
    output_buffer = io.StringIO()
    sys.stdout = output_buffer
    model.optimize()
    report = output_buffer.getvalue()
    sys.stdout = _temp
    return model, report

