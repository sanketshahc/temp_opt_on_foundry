
# # from pyspark.sql import functions as F

# @dataclass
# class AdmmIterRecord:
#     # run_id: str
#     iter: int
#     y_emp: float
#     y_ord: float
#     z: float
#     lam: float
#     rho: float
#     r_pri: float
#     s_du: float
#     emp_obj: Optional[float] = None
#     ord_obj: Optional[float] = None
#     emp_status: Optional[str] = None
#     ord_status: Optional[str] = None
#     emp_runtime: Optional[float] = None
#     ord_runtime: Optional[float] = None
#     notes: Optional[str] = None



# def expanded_transform(**log_datasets):
#     def decorator(fn):
#         @wraps(fn)
#         def wrapper(*args,**kwargs):
#             return fn(*args,**kwargs)
#         return wrapper
#     decorated_transform = incremental()(transform(**log_datasets)(decorator)) 
#     return decorated_transform


# @expanded_transform(**TRANSFORM_ARGS)
# def compute(orders_log_0, orders_log, employees_log_0, employees_log, coord_log_0, coord_log):
#     # incremental handling, empty set handling
#     coordinator_step(orders_log, employees_log, coord_log)


# @transform(df_out = Output(f"{PATH}/0_orders_log"))
# def make_empty_order_log(ctx,df_out): df_out.write_dataframe(ctx.spark_session.createDataFrame([], LOG_SCHEMA))


# @transform(df_out = Output(f"{PATH}/0_employees_log"))
# def make_empty_employee_log(ctx, df_out): df_out.write_dataframe(ctx.spark_session.createDataFrame([], LOG_SCHEMA))


# @transform(df_out = Output(f"{PATH}/0_coord_log"))
# def make_empty_coord_log(ctx, df_out): 
#     # empty byproduct, not used in production
#     df_out.write_dataframe(ctx.spark_session.createDataFrame([], LOG_SCHEMA))

# def run_transforms():
#     #failure case
#     TRANSFORMS_MAP = {
#         'orders_log': make_empty_order_log,
#         'employees_log': make_empty_employee_log,
#         'coord_log': make_empty_coord_log
#     }
#     for dset, tform in TRANSFORMS_MAP.items():
#         try:
#             _log = Output(f"{PATH}/{dset}") if dset == 'coord_log' else Input(f"{PATH}/{dset}")
#             TRANSFORM_ARGS.update({f"{dset}": _log})
#         except Exception:
#             TRANSFORMS.append(tform)
    
#     if len(TRANSFORMS) > 0:
#         return

#     TRANSFORMS.append(compute)