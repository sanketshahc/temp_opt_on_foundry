from palantir_models.transforms import ModelOutput, ModelInput
from palantir_models.experiments import ErrorHandlerType
from transforms.api import Input, transform, Output, configure
from transforms.external.systems import EgressPolicy, Credential, ExportControl, use_external_systems
from main.model_adapters.mod_adapter import OptimizerAdapter
import gurobipy as gp
import pandas as pd
import itertools as it
import datetime
import os, sys, io
import tempfile
from .our_model import GurobiModelWrapper
from .. import utils as U
capture = U.capture
import logging
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)
# from traceback import print_stack as T

### TODO ###
# Add constraints for the *opposite direction* of time alignment. 
# Right now the design does not ensure that t-values line up with the actual sequencing, 
# and in some cases it produces excessively large t’s. 
#
# As it stands, the formulation effectively ignores sequencing—because each order 
# just returns to the depot—so the order in which they’re picked doesn’t matter. 
# If orders were chained, though, the sequence would *change the outcome*. 

# Fix: 
#   1. Add sequencing-aware constraints so that t-values reflect the true order. 
#   2. Update the evaluator’s k-estimation to use single-item orders 
#      for proper time equivalence.

time_limit = datetime.timedelta(minutes=30) # tokenserver limit is 10% of this
@use_external_systems(
    egress = EgressPolicy("ri.resource-policy-manager.global.network-egress-policy.ab6a7a4f-37a4-4851-9d94-9aba20089423"),
    creds = Credential("ri.credential..credential.aec8795c-26b7-4789-862e-e14fd3fa7026"),
    export = ExportControl(markings=["e0b7045b-f3e9-4cdb-a0a0-95f8003260e3"])
)
@configure(["DRIVER_MEMORY_OVERHEAD_EXTRA_EXTRA_LARGE", "DRIVER_CORES_EXTRA_LARGE"], allowed_run_duration=time_limit)
@transform(
    training_data_input=Input("ri.foundry.main.dataset.82164bd0-a090-461f-a62c-5f24f2f67bdd"),
    model_output=ModelOutput("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ss_optimization_model")
)   
def compute(training_data_input, model_output, egress, creds, export):
    training_df = training_data_input.dataframe().toPandas()  
    # training_df = training_df.sample(10)
    token_time_limit = time_limit * .5
    params = { 
        "TokenServer": creds.get("address"),  
        "ServerPassword": creds.get("password"),
        }
    i, t =  0, datetime.datetime.now()
    while True:
        i += 1
        log.info(f"trial {i}")
        try:
            log.info("trying tokenserver")
            env = gp.Env(params=params)
            break
        except Exception as E:
            elapsed = datetime.datetime.now() - t
            log.info(E)
            log.info(f"Attempt #{i} failed")
            if elapsed > token_time_limit:
                log.info("TokenServer Timeout…aborting")
                break
    
    env.start()    

    gp_model = gp.Model("Optimization Model", env=env)
    with capture(log):
        gp_model = train_model(gp_model, training_df)
    
    experiment = model_output.create_experiment(
        name="optim_metrics",
        error_handler_type = ErrorHandlerType.WARN
        )
    log.info(U.general_model_descriptors(gp_model))
    lp_metrics = U.compute_lp_distance(gp_model)
    experiment.log_metrics(lp_metrics)
    matrix = U.create_sparsity_matrix(gp_model)
    with tempfile.TemporaryDirectory() as tmp_dir:
        plt_file = os.path.join(tmp_dir, "plot.png")
        plot = U.plot_sparsity_matrix(matrix)
        plot.savefig(plt_file)
        # experiment.log_plot("Plot", plot)
        experiment.log_image("Sparsity Matrix", image=plt_file)
    
    # add assignments output (picker-order    
    pick_date = training_df["pick_date"].max()
    model = GurobiModelWrapper(gp_model, matrix, pick_date)
    # Wrap the trained model in a ModelAdapter
    foundry_model_adapter = OptimizerAdapter(model)
    # Once the model and experiment are published, they are immediately visible in the model page
    model_output.publish(
        model_adapter=foundry_model_adapter,
        experiment = experiment
    )
    gp_model.dispose()

def train_model(model, order_df: pd.DataFrame) -> gp.Model:
    """
    Sets:
    - I: Set of storage locations (including the depot S); i, j, k ∈ {1, 2, …, G} ∪ {S}
    - R: Set of pickers; r ∈ {1, 2, …, R′}
    - O: Set of orders; o ∈ {1, 2, …, O′}

    Parameters:
    - C₍r₎: Load carrying capacity of picker r
    - D₍ij₎: Travel time between storage locations i and j
    - Q₍oi₎: Quantity of item from storage location i in order o
    - K₍oi₎: 1 if an item from storage location i is in order o; 0 otherwise
    - L₍i₎: Load of an item from storage location i
    - M: Big M – a large number used in sub-tour elimination constraints
    - T₍M₎: Maximum available time for picking
    - A₍W₎: Average workload

    Binary Variables:
    - x₍or₎: 1 if order o is assigned to picker r; 0 otherwise
    - y₍oijr₎: 1 if storage location i is visited right before storage location j in order o by picker r; 0 otherwise

    Positive Variables:
    - t₍oir₎: Time at which picker r enters storage location i when picking order o
    - p₍or₎: Picking completion time of order o by picker r
    - u₍r₎: Absolute difference between the workload of picker r and the average workload

    T.StructType([
        T.StructField('Pick_Date', T.DateType()),
        T.StructField('Order_Date', T.DateType()),
        T.StructField('Employee_Name', T.StringType()),
        T.StructField('Employee_Id', T.StringType()),
        T.StructField('Item_ID', T.StringType()),
        T.StructField('Case_Weight', T.DoubleType()),
        T.StructField('Order_Number', T.StringType()),
        T.StructField('Area', T.StringType()),
        T.StructField('Quantity_Invoiced', T.DoubleType())
    ])
    """
    
    _distances = {
        ("J", "E"): 3.1, 
        ("E", "G"): 3.5, 
        ("E", "F"): 4.0, 
        ("F", "HI"): 2.5, 
        ("G", "HI"): 3.7, 
        ("E", "D"): 5.3,
        ("E", "C"): 4.9, 
        ("C", "B"): 4.1, 
        ("D", "C"): 5.9, 
        ("D", "B"): 7.8, 
        ("E", "B"): 6.8, 
        ("B", "A"): 3.6, 
        ("J", "K"): 4.0, 
        ("J", "L"): 6.0, 
        ("L", "D"): 1.3, 
        ("K", "D"): 1.3, 
        ("E", "L"): 7.1, 
        ("E", "K"): 4.8
    }
    distances = U.create_complete_distances(_distances)
    items = order_df["item_id"].unique().tolist() # unique itesm
    item_areas = order_df.groupby("item_id").agg({"area": "first"})
    item_areas.loc["depot"] = pd.Series({"area":"J"})
    nodes = items
    nodes.append("depot")
    orders = order_df.order_number.unique().tolist()
    ## Later, 
    pickers = order_df["employee_id"].unique().tolist()[:8]
    cap_picker = {r:2500 for r in pickers}
    max_time = 60*60*12
    M = max_time / 12
    arcs = [item for item in it.product(nodes,nodes)]
    loca = lambda i: item_areas.loc[i]["area"]
    arc_distances = {(i, j): distances.get((loca(i), loca(j)), 0) * 20 + 30 for (i, j) in arcs}
    invoice_groups = order_df.groupby(["order_number", "item_id"]).agg({"quantity_invoiced":"sum"})

    order_items = lambda o: invoice_groups.loc[o, ...].index.to_list() + ["depot"] #items in a given order
    add_depots = [(o, "depot") for o in orders]
    OIJR = [
        (o, i, j, r) 
        for o in invoice_groups.index.levels[0] 
        for i, j in it.permutations(order_items(o), 2) 
        for r in pickers
        ]

    ## Make Model, Add Vars
    # W1 = 0.7  # Weight for the first term in the objective function
    # W2 = 0.3  # Weight for the second term in the objective function
    # M = 1000000  # Big M value for constraints

    # Additional variables
    # u = model.addVars(pickers, vtype=gp.GRB.CONTINUOUS, name="u")  # Workload difference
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
    # # --------------------------------------------------------------------------------
    # # 1. Objective Function and Parameters:
    # #    - W₍1₎ and W₍2₎ are parameters indicating the relative importance of two terms in the
    # #      objective function; W₍1₎ + W₍2₎ = 1.
    # #    - Objective: Maximize (W₍1₎ · [∑₍ₒ∈O₎ ∑₍ᵣ∈R₎ x₍or₎] - W₍2₎ · [∑₍ᵣ∈R₎ u₍r₎]).
    # # --------------------------------------------------------------------------------
    model.ModelSense = gp.GRB.MAXIMIZE
    model.setObjective(
        gp.quicksum(x[o,r] for o in orders for r in pickers),
        gp.GRB.MAXIMIZE
    )
    # # --------------------------------------------------------------------------------
    # # 2. Order Assignment Constraint:
    # #    - Each order can be assigned to at most one picker.
    # #    - For every order o: ∑₍ᵣ∈R₎ x₍or₎ ≤ 1.
    # # --------------------------------------------------------------------------------
    # Constraint set (2): Each order can be assigned to at most one picker
    # log.info("Adding Constraint (2)")
    model.addConstrs(
        (gp.quicksum(x[o, r] for r in pickers) <= 1 for o in orders),
        name = "OrderAssignment"
    )
    # # --------------------------------------------------------------------------------
    # # 3. Picker Load Capacity Constraint:
    # #    - When an order is assigned to a picker, the total weight of items in that order must not
    # #      exceed the picker's load-carrying capacity.
    # #    - For every picker r and order o: ∑₍ᵢ∈G∪S₎ (Q₍oi₎ · L₍i₎ · x₍or₎) ≤ C₍r₎.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (gp.quicksum(x[o, r] * i for i in invoice_groups.loc[o, "quantity_invoiced"].values) <= cap_picker[r]
        for r, o in it.product(pickers, orders)),
        name = "PickerCapacity"
    )
    # # --------------------------------------------------------------------------------
    # # 4. Single Visit Per Storage Location Constraint:
    # #    - Limits the number of times a picker can visit a storage location to at most once for each
    # #      order on each picking tour.
    # #    - For every order o, storage location j ∈ G∪S, and picker r:
    # #      ∑₍ᵢ∈G∪S, ᵢ≠ⱼ₎ y₍oijr₎ ≤ 1.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for i in order_items(o)) <= 1
        for (o, j), r in it.product(invoice_groups.index.values.tolist() + add_depots, pickers)),
        name = "SingleVisit"
    )
    # # --------------------------------------------------------------------------------
    # # 5. Tour Start at Depot Constraint:
    # #    - If an order is assigned to a picker, the picker should start their picking tour at the depot.
    # #    - For every order o and picker r:
    # #      ∑₍ⱼ∈G₎ y₍oSjr₎ = x₍or₎, where S denotes the depot.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for j in items) == x[o, r]
        for o, r, i in it.product(
            orders,
            pickers,
            ["depot",]
            )),
        name = "StartAtDepot"
    )
    # # --------------------------------------------------------------------------------
    # # 6. Tour End at Depot Constraint:
    # #    - If an order is assigned to a picker, the picker should end their picking tour at the depot.
    # #    - For every order o and picker r:
    # #      ∑₍ᵢ∈G₎ y₍oisr₎ = x₍or₎, where S denotes the depot.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (gp.quicksum(y.get((o, i, j, r), 0) for i in items) == x[o, r]
        for o, r, j in it.product(
            orders,
            pickers,
            ["depot",]
            )),
        name = "EndAtDepot"
    )
    # # --------------------------------------------------------------------------------
    # # 7. Required Storage Locations Visit Constraint:
    # #    - If an order is assigned to a picker (i.e., x₍or₎ = 1), then the picker must visit all
    # #      storage locations that contain items for that order.
    # #    - For every order o, storage location j ∈ G, and picker r:
    # #      Q₍oi₎ · x₍or₎ ≤ M · (∑₍ᵢ∈G∪S₎ y₍oijr₎).
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (x[o, r] <= gp.quicksum(y.get((o, i, j, r), 0) for i in order_items(o))
        for (o, j), r in it.product(invoice_groups.index.values, pickers)),
        name = "VisitAllItems"
    )
    # # --------------------------------------------------------------------------------
    # # 8. Restriction to Order Items Constraint:
    # #    - Ensures that a picker visits a storage location only if the item at that location is part of
    # #      the order.
    # #    - For every order o, storage location j ∈ G, and picker r:
    # #      ∑₍ᵢ∈G∪S₎ y₍oijr₎ ≤ K₍oi₎.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (y.get((o, i, j, r), 0) <= x[o, r] for o, i, j, r in OIJR),
        name = "OnlyVisitAssignedItems"
    )
    # # --------------------------------------------------------------------------------
    # # 9. Tour Continuity Constraint:
    # #    - Guarantees continuity of a picker's tour: if a picker visits a storage location, they must
    # #      also leave it to another location.
    # #    - For every order o, storage location j ∈ G∪S, and picker r:
    # #      ∑₍ᵢ∈G∪S, ᵢ≠ⱼ₎ y₍oijr₎ = ∑₍ₖ∈G∪S, ₖ≠ⱼ₎ y₍ojkr₎.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        ((gp.quicksum(y.get((o, i, j, r), 0) for j in order_items(o))
        == gp.quicksum(y.get((o, j, i, r), 0) for j in order_items(o)))
        for o, r in it.product(orders, pickers)
        for i in order_items(o)),
        name = "FlowConservation"
    )
    # # --------------------------------------------------------------------------------
    # # 11. Time Calculation (Depot to First Stop – Lower Bound):
    # #     - When a picker leaves the depot to a storage location, the time at that location (t₍ojr₎) must be
    # #       at least D₍ij₎ - M · (1 - y₍oijr₎).
    # #     - For every order o, with i = S (depot), j ∈ G, and picker r:
    # #       t₍ojr₎ ≥ D₍ij₎ - M · (1 - y₍oijr₎).
    # # --------------------------------------------------------------------------------
    # # 12. Time Calculation (Depot to First Stop – Upper Bound):
    # #     - Limits the time at the first storage location.
    # #     - For every order o, with i = S (depot), j ∈ G, and picker r:
    # #       t₍ojr₎ ≤ D₍ij₎ + M · (1 - y₍oijr₎).
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (t[o, j, r] >= arc_distances[(i, j)] - M * (1 - y.get((o, i, j, r), 0))
        for (o, i, j, r) in OIJR
        if i == "depot"),
        name = "FirstLocationTime-lower"
    )
    model.addConstrs(
        (t[o, j, r] <= arc_distances[(i, j)] + M * (1 - y.get((o, i, j, r), 0))
        for (o, i, j, r) in OIJR
        if i == "depot"),
        name = "FirstLocationTime"
    )
    # # --------------------------------------------------------------------------------
    # # 13. Subtour Elimination for Tour Progression (Lower Bound):
    # #     - For consecutive storage locations (excluding the depot), t₍ojr₎ must be at least
    # #       t₍oir₎ + D₍ij₎ - M · (1 - y₍oijr₎).
    # #     - For every order o, i, j ∈ G, and picker r:
    # #       t₍ojr₎ ≥ t₍oir₎ + D₍ij₎ - M · (1 - y₍oijr₎).
    # # --------------------------------------------------------------------------------
    # # 14. Subtour Elimination for Tour Progression (Upper Bound):
    # #     - t₍ojr₎ must be no more than t₍oir₎ + D₍ij₎ + M · (1 - y₍oijr₎).
    # #     - For every order o, i, j ∈ G, and picker r:
    # #       t₍ojr₎ ≤ t₍oir₎ + D₍ij₎ + M · (1 - y₍oijr₎).
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (t[o, j, r] >= t[o, i, r] + arc_distances[(i, j)] - M * (1 - y.get((o, i, j, r), 0))
        for (o, i, j, r) in OIJR
        if i != "depot"),
        name = "SubtourElimination"
    )
    model.addConstrs(
        (t[o, j, r] <= t[o, i, r] + arc_distances[(i, j)] + M * (1 - y.get((o, i, j, r), 0))
        for (o, i, j, r) in OIJR
        if i != "depot"),
        name = "SubtourElimination"
    )
    # # --------------------------------------------------------------------------------
    # # 18. Order Completion Time Constraint:
    # #     - The picking completion time p₍or₎ is the time the picker returns to the depot.
    # #     - For every order o, with i = S (depot), and picker r:
    # #       p₍or₎ = t₍oir₎.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (T[o, r] >= t[o, i, r] for (o, i), r in it.product(invoice_groups.index.values.tolist() + add_depots, pickers)),
        name = "OrderCompletionTime"
    )
    # # --------------------------------------------------------------------------------
    # # 19. Total Available Picking Time Constraint:
    # #     - The sum of p₍or₎ for all orders assigned to a picker must not exceed T₍M₎.
    # #     - For every picker r:
    # #       Σ₍ₒ∈O₎ p₍or₎ ≤ T₍M₎.
    # # --------------------------------------------------------------------------------
    model.addConstrs(
        (gp.quicksum(T[o, r] * x[o,r] for o in orders) <= max_time for r in pickers),
        name = "MaxPickingTime"
    )

    model.addConstrs(
        (T[o, r] <= M  for o in orders for r in pickers)
    )

    # Additional constraint: Every picker must have at least 1 order
    model.addConstrs(
        (gp.quicksum(x[o, r] for o in orders) >= 1 for r in pickers),
        name = "MinimumPickerUtilization"
    ) 

    model.optimize()
    return model