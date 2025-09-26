from transforms.api import transform, Input, Output, lightweight
from pyspark.sql import DataFrame, types as T, functions as F
import datetime
import random
from ..utils import make_email
from .scheduling import availability_backing, assignments_backing, operating_dates_backing
import logging
log = logging.getLogger(__name__)
W = 800

"""
Items <==> Orders via Order-Items
Schedule <== Employees
Customers ==> Orders
Orders <==> Employees via Picker-Orders
Schedule <==> Orders via dummy_dates
"""


@transform(
    source_df=Input("ri.foundry.main.dataset.bfe05179-e722-4512-9de9-596a12a430be"),
    training_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ss_training_data"),
    run_id = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/ADMM/run_id"),
    assignments_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/assignments_backing"),
    employees = Input("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/employees_backing"),
    orders = Input("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/orders_backing"),
) 
def compute_regular(
    ctx, 
    source_df, 
    training_out,
    run_id,
    orders, 
    employees,
    assignments_out 
    ):
    # downsize data sample for resource constraints. Will need until countainer is implemented....
    source_df = source_df.dataframe()
    # #write out
    training = training_data(source_df, W)
    run_id_df = training.select(F.col("pick_date")).agg({'pick_date':'first'}).withColumnRenamed('first(pick_date)','run_id')
    run_id.write_dataframe(run_id_df)
    training_out.write_dataframe(training)
    assignments = assignments_backing(ctx, orders.dataframe(), employees.dataframe(), run_id_df)
    assignments_out.write_dataframe(assignments)


# @transform(
#     source_df = Input("ri.foundry.main.dataset.bfe05179-e722-4512-9de9-596a12a430be"),
#     items_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/items_backing"),
#     employees_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/employees_backing"),
#     orders_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/orders_backing"),
#     order_items_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/order_items_backing"),
#     customers_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/customers_backing"),
#     availabilities_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/availability_backing"),
#     operating_dates_out = Output("/Fujitsu-presales01-bbcdda/Palantir Technical Verification/[佐藤R] Gurobi_Investigation/sshah/operating_dates_backing"),
# ) 
# def compute_single(
#     ctx, 
#     source_df, 
#     orders_out, 
#     order_items_out,
#     employees_out, 
#     items_out, 
#     customers_out, 
#     availabilities_out,
#     operating_dates_out,
#     ):
#     # downsize data sample for resource constraints. Will need until countainer is implemented....
#     source_df = source_df.dataframe()
#     print("this is STDOUT")
#     # #write out
#     items_out.write_dataframe(
#         items_backing(source_df)
#         )
#     orders = orders_backing(source_df)z
#     orders_out.write_dataframe(orders)
#     employees = employees_backing(source_df)
#     employees_out.write_dataframe(employees)
#     operating_dates = operating_dates_backing(ctx,orders)
#     operating_dates_out.write_dataframe(operating_dates)
#     availabilities = availability_backing(ctx,operating_dates,employees)
#     availabilities_out.write_dataframe(availabilities)
#     customers = customers_backing(source_df)
#     customers_out.write_dataframe(customers)
#     order_items_out.write_dataframe(order_items_backing(source_df))
    

def training_data(source_df: DataFrame, w=1200) -> DataFrame:
    df = source_df.select(
        "PICK_START",
        "ORDERED_DATE", 
        "PICKER_NAME",
        "hash_index",
        "ITEM_ID",
        "case_weight",
        "ORDER_NUMBER",
        "Area",
        "QUANTITY_INVOICED",
        "TIME_TO_PICK"
    )
    df = df.withColumnsRenamed(
        {
            "PICK_START":         "pick_date",
            "ORDERED_DATE":       "order_date", 
            "PICKER_NAME":        "employee_name",
            "hash_index":         "employee_id",
            "ITEM_ID":            "item_id",
            "case_weight":        "case_weight",
            "ORDER_NUMBER":       "order_number",
            "Area":               "area",
            "QUANTITY_INVOICED":  "quantity_invoiced",
            "TIME_TO_PICK":       "time_to_pick"
        }
    )
    assert df.schema["pick_date"].dataType == T.DateType(), df.schema["pick_date"].dataType
    print("Columns selected and transformation started.")
    d = datetime.date.today()
    while True:
        cnt = df.filter(F.col("pick_date") == F.lit(d)).count()
        if cnt > 0:
            break
        d += datetime.timedelta(days=1)

    df = df.filter(F.col("pick_date") == F.lit(d))
    r = w / df.count() # Limit for df size.
    if r < 1:
        df = df.limit(w)
        # ---- ROUND DOWN: drop the entire last order that appears in top w ----
        last_order = df.select("order_number").collect()[-1][0]
        df = df.filter(F.col("order_number") != F.lit(last_order))

    return df


def items_backing(source_df: DataFrame):
    i = "ITEM_ID"
    items = source_df.select(
        "ITEM_ID",
        "Inventory_Category",
        "Item_Description",
        "Warehouse_Category",
        "Area",
        "LOT_NUMBER",
        "case_weight",
        "case_length",
        "case_height",
        "case_width",
        "case_qty",
    )
    items = items.dropDuplicates([i])
    items = items.withColumnsRenamed({
        "ITEM_ID":             "item_id",
        "Inventory_Category":  "inventory_category",
        "Item_Description":    "item_description",
        "Warehouse_Category":  "warehouse_category",
        "Area":                "warehouse_area",
        "LOT_NUMBER":          "lot_number",
        "case_weight":         "case_weight",
        "case_length":         "case_length",
        "case_height":         "case_height",
        "case_width":          "case_width",
        "case_qty":            "case_quantity",
    })
    return items


def orders_backing(source_df: DataFrame):
    o = "ORDER_NUMBER"
    orders = source_df.select(
        "ORDER_NUMBER",
        "ORDER_TYPE",
        "ORDER_SOURCE",
        "ORDERED_DATE",
        "PICK_START",
        "ORDER_LINES_COUNT",
        "CUSTOMER_NUMBER",
        "INVC_NUMBER",
        "INVC_DATE",
    ) 
    orders = orders.dropDuplicates([o])
    orders = orders.withColumnsRenamed({
        "ORDER_NUMBER":       "order_number",
        "ORDER_TYPE":         "order_type",
        "ORDER_SOURCE":       "order_source",
        "ORDERED_DATE":       "ordered_date",
        "PICK_START":         "pick_date",
        "ORDER_LINES_COUNT":  "order_lines_count",
        "CUSTOMER_NUMBER":    "customer_number",
        "INVC_NUMBER":        "invoice_number",
        "INVC_DATE":          "invoice_date",
    })
    return orders


def order_items_backing(source_df: DataFrame):
    source_df = source_df.select("ORDER_NUMBER", "ITEM_ID")
    oi = source_df.dropDuplicates()
    oi = oi.withColumnsRenamed({
        "ORDER_NUMBER":"order_number",
        "ITEM_ID":     "item_id",
    })
    return oi.orderBy("order_number").withColumn("id", F.monotonically_increasing_id())


def customers_backing(source_df: DataFrame):
    g = "CUSTOMER_NUMBER"
    cols = [
        "CUSTOMER_NAME",
        "SALESREP",
        "TERRITORY",
        "CUSTOMER_SHIPTO"
    ]
    customers = source_df.select(g, *cols)
    customers = customers.groupby(g).agg(
        {col: "first" for col in cols}
    )
    return customers.withColumnsRenamed({
        "first(CUSTOMER_NAME)" : "customer_name",
        "first(CUSTOMER_SHIPTO)": "customer_shipto",
        "first(TERRITORY)"      : "territory",
        "first(SALESREP)"       : "sales_rep"
    })


def employees_backing(source_df: DataFrame) -> DataFrame:
    emp = (
        source_df
        .select("PICKER_NAME", "hash_index")
        .distinct()
        .withColumnsRenamed({
            "PICKER_NAME": "name",
            "hash_index":  "id"
        })
        .withColumn(
            "email",
            F.udf(make_email, T.StringType())(F.col("name"))
        )
        .withColumn(
            "role",
            F.when(F.rand() < 0.1, F.lit("Manager"))
             .otherwise(F.lit("Picker"))
        )
        .withColumn("is_manager",       F.col("role") == F.lit("Manager"))
        .withColumn("can_drive_forklift", F.rand() > 0.5)
        .withColumn("ot_eligible",        F.rand() > 0.3)
        .withColumn("hourly_wage", 
                    (F.rand() * 20 + 15).cast("double"))
        .withColumn("max_weekend_shifts_per_month",
                    F.floor(F.rand() * 9).cast("int"))
        .withColumn("min_consecutive_hours",
                    (F.floor(F.rand() * 3) + 4).cast("int"))
        .withColumn("max_consecutive_hours",
                    (F.floor(F.rand() * 5) + 8).cast("int"))
        .withColumn("max_hours_per_2_weeks",
                    (F.floor(F.rand() * 41) + 60).cast("int"))
    )
    
    ids = emp.select(F.col("id")).rdd.flatMap(lambda row: row).collect()
    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    prefs_map = {
        _id: set(random.sample(range(1, 8), 3))
        for _id in ids
    }

    @F.udf(returnType=T.MapType(T.IntegerType(), T.BooleanType()))
    def make_pref_map(emp_id: int):
        chosen = prefs_map[emp_id]
        return {d: (d in chosen) for d in range(1, 8)}

    emp = emp.withColumn("pref_map", make_pref_map(F.col("id")))

    for idx, day_name in enumerate(days, start=1):
        emp = emp.withColumn(
            f"Pref_{day_name}",
            F.col("pref_map")[F.lit(idx)]
        )

    return emp.drop(F.col("pref_map"))

# def initial_assignments_availability_backing(ctx, orders: DataFrame, employees: DataFrame):
#     # 1. Determine the overall date range from the orders DataFrame:
#     #    - min_date: the earliest pick_date
#     #    - max_date: the latest pick_date
#     #    - date_range: number of days between them
#     min_date, max_date = orders.select(
#         F.min("pick_date"), 
#         F.max("pick_date")
#     ).first()
#     date_range = (max_date - min_date).days  

#     # 2. Gather and replicate employee IDs to create pools:
#     #    - emps: list of all employee IDs
#     #    - all_emps: replicate each ID ~5 days per week for the entire range
#     #    - all_emps_assigned: a separate copy for assigned‐slot sampling
#     emps = employees.select("id").rdd.flatMap(lambda x: x).collect()
#     all_emps = [e for e in emps for _ in range(date_range // 7 * 5)]
#     all_emps_assigned = all_emps.copy()

#     # 3. Define helper lambdas for random selection & time computations:
#     emp = lambda pool: pool.pop(random.randrange(0, len(pool)))
#     st = lambda d: datetime.datetime(
#         *d.timetuple()[:3],
#         hour=random.randint(5, 13),
#         minute=0,
#         tzinfo=datetime.timezone(datetime.timedelta(hours=-5), name='EST')
#     )
#     dt = lambda: datetime.timedelta(hours=random.randint(3, 10))
#     start_end_a = lambda start, dur: (start, start + dur)
#     shift_start = lambda d: datetime.datetime(
#         *d.timetuple()[:3],
#         hour=8,
#         minute=0,
#         tzinfo=datetime.timezone(datetime.timedelta(hours=-5), name='EST')
#     )
#     shift_end = lambda d: datetime.datetime(
#         *d.timetuple()[:3],
#         hour=17,
#         minute=0,
#         tzinfo=datetime.timezone(datetime.timedelta(hours=-5), name='EST')
#     )

#     # 4. Initialize containers for the three output tables:
#     availabilities = []
#     assignments    = []
#     dates          = []

#     # 5. Loop over each day in the date range to generate slots:
#     for i in range(date_range):
#         d = min_date + datetime.timedelta(days=i)

#         # 5a. available_slots comprehension:
#         #     Inner list comp:
#         #       - For _ in range(10): 
#         #           * pick a random employee from all_emps (pop removes it)
#         #           * compute a random start time st(d) and random duration dt()
#         #           * pair them into (employee_id, (start, end))
#         #     Outer list comp:
#         #       - Unpack each tuple into e (the employee ID) and (s, n)=(start, end)
#         #       - Build a 4‐tuple: (employee_id, date, start, end)
#         available_slots = [
#             (
#                 emp(all_emps),       # pick a random employee
#                 d,                   # the current date
#                 *start_end_a(st(d), dt())  # unpack (start, end)
#             )
#             for _ in range(10)
#         ]

#         # 5b. assigned_slots comprehension:
#         #     - For each of 10 samples:
#         #         * pick a random employee from all_emps_assigned
#         #         * use fixed shift_start(d) and shift_end(d)
#         #     - Build a list of (employee_id, date, shift_start, shift_end)
#         assigned_slots = [
#             (emp(all_emps_assigned), d, shift_start(d), shift_end(d))
#             for _ in range(10)
#         ]

#         # 5c. Collect the date tuples (for a separate calendar table)
#         dates.append((d, d))

#         # 5d. Accumulate into master lists
#         assignments.extend(assigned_slots)
#         availabilities.extend(available_slots)

#     # 6. Convert the date tuples into a Spark DataFrame of operating dates
#     dummy_dates_df = ctx.spark_session.createDataFrame(
#         dates, 
#         ["dates_a", "dates_b"]
#     )

#     print(f"assignments::{assignments}")
#     print(f"availabilities::{availabilities}")

#     # 7. Build and index the assignments DataFrame
#     assignments_df = ctx.spark_session.createDataFrame(
#         assignments,
#         ["employee_id", "date", "start_time", "end_time"]
#     ).withColumn("ID", F.monotonically_increasing_id())

#     # 8. Build and index the availabilities DataFrame
#     availabilities_df = ctx.spark_session.createDataFrame(
#         availabilities,
#         ["employee_id", "date", "start_time", "end_time"]
#     ).withColumn("ID", F.monotonically_increasing_id())

#     # 9. Return the three DataFrames
#     return assignments_df, availabilities_df, dummy_dates_df
