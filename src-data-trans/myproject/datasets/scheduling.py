from transforms.api import transform, Input, Output
from pyspark.sql import functions as F, types as T
from pyspark.sql.window import Window as W
import datetime


# 1) Operating dates over the full orders range
def operating_dates_backing(ctx, orders):
    """
    Returns a DataFrame[operating_date: DATE] covering the full range of orders.pick_date.
    """
    spark = ctx.spark_session

    mm = orders.select(
        F.min(F.col("pick_date").cast("date")).alias("min_d"),
        F.max(F.col("pick_date").cast("date")).alias("max_d"),
    ).first()
    min_date, max_date = mm.min_d, mm.max_d

    dates = (
        spark.range(1)
        .withColumn(
            "date",
            F.explode(
                F.sequence(
                    F.lit(min_date).cast("date"),
                    F.lit(max_date).cast("date"),
                    F.expr("INTERVAL 1 DAY"),
                )
            ),
        )
        .select(F.col("date").cast("date").alias("date"))
    )

    operating_dates = dates.select(F.col("date").alias("operating_date"))
    return operating_dates


# 2) Assignments for the limited horizon: run_id .. run_id+7 (inclusive)
def assignments_backing(ctx, orders, employees, run_id, seed: int = 123):
    """
    Returns a DataFrame[employee_id, date, start_time, end_time, ID] of assigned 08:00–17:00 shifts
    for the window [run_id, run_id+7]. Demand proxy comes from orders in that window.
    """
    spark = ctx.spark_session
    min_date = run_id.first()[0]
    max_date = min_date + datetime.timedelta(days=7)

    # (a) dates in horizon
    dates = (
        spark.range(1)
        .withColumn(
            "date",
            F.explode(
                F.sequence(
                    F.lit(min_date).cast("date"),
                    F.lit(max_date).cast("date"),
                    F.expr("INTERVAL 1 DAY"),
                )
            ),
        )
        .select(F.col("date").cast("date").alias("date"))
    )

    # (b) demand proxy from orders, filtered to horizon
    daily_demand = (
        orders
        .withColumn("date", F.col("pick_date").cast("date"))
        .groupBy("date")
        .agg(F.count("*").alias("orders_cnt"))
    )

    # (c) target number of assigned slots per day (tunable heuristic)
    target = (
        dates.join(daily_demand, "date", "left")
        .fillna({"orders_cnt": 0})
        .withColumn(
            "assigned_slots_target",
            F.greatest(F.lit(4), F.ceil(F.col("orders_cnt") / F.lit(20)))  # ~1 per 20 orders, min 4
        )
    )

    # (d) helper: 08:00–17:00 shift bounds
    s_start = F.to_timestamp(F.concat_ws(" ", F.col("date"), F.lit("08:00:00")))
    s_end   = F.to_timestamp(F.concat_ws(" ", F.col("date"), F.lit("17:00:00")))

    # (e) employee×date grid with weekday preference + RNG
    pref_cols = [f"Pref_{d}" for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]]

    grid = (
        employees.select(
            F.col("id"),
            F.col("min_consecutive_hours"),
            F.col("max_consecutive_hours"),
            F.col("max_hours_per_2_weeks"),
            *[F.col(c) for c in pref_cols if c in employees.columns],
        )
        .crossJoin(dates)
        .withColumn("dow", F.date_format("date", "E"))  # Mon/Tue/...
        .withColumn(
            "pref_flag",
            F.when(F.col("dow") == "Mon", F.col("Pref_Mon"))
             .when(F.col("dow") == "Tue", F.col("Pref_Tue"))
             .when(F.col("dow") == "Wed", F.col("Pref_Wed"))
             .when(F.col("dow") == "Thu", F.col("Pref_Thu"))
             .when(F.col("dow") == "Fri", F.col("Pref_Fri"))
             .when(F.col("dow") == "Sat", F.col("Pref_Sat"))
             .otherwise(F.col("Pref_Sun"))
             if set(pref_cols).issubset(set(employees.columns)) else F.lit(True)
        )
        .withColumn("rv", F.rand(seed))
    )

    # (f) pick employees per day up to target, by random order
    w_day = W.partitionBy("date").orderBy(F.col("rv"))
    assigned_pick = (
        grid
        .withColumn("rnk", F.row_number().over(w_day))
        .join(target, "date")
        .where(F.col("rnk") <= F.col("assigned_slots_target"))
        .select(
            F.col("id").alias("employee_id"),
            F.col("date"),
            s_start.alias("start_time"),
            s_end.alias("end_time"),
        )
        .withColumn("ID", F.monotonically_increasing_id())
    )

    return assigned_pick


    # 3) Availabilities over ALL operating dates (passed in)
def availability_backing(ctx, operating_dates_df, employees, seed: int = 123):
    """
    Returns a DataFrame[employee_id, date, start_time, end_time, ID] of *one* availability window
    per employee per day (longest randomly generated), for ALL operating dates provided.
    """
    # (a) ensure column name
    dates = operating_dates_df.select(F.col("operating_date").cast("date").alias("date"))

    # (b) employee×date grid with weekday preference + RNG
    pref_cols = [f"Pref_{d}" for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]]

    grid = (
        employees.select(
            F.col("id"),
            F.col("min_consecutive_hours"),
            F.col("max_consecutive_hours"),
            F.col("max_hours_per_2_weeks"),
            *[F.col(c) for c in pref_cols if c in employees.columns],
        )
        .crossJoin(dates)
        .withColumn("dow", F.date_format("date", "E"))
        .withColumn(
            "pref_flag",
            F.when(F.col("dow") == "Mon", F.col("Pref_Mon"))
             .when(F.col("dow") == "Tue", F.col("Pref_Tue"))
             .when(F.col("dow") == "Wed", F.col("Pref_Wed"))
             .when(F.col("dow") == "Thu", F.col("Pref_Thu"))
             .when(F.col("dow") == "Fri", F.col("Pref_Fri"))
             .when(F.col("dow") == "Sat", F.col("Pref_Sat"))
             .otherwise(F.col("Pref_Sun"))
             if set(pref_cols).issubset(set(employees.columns)) else F.lit(True)
        )
        .withColumn("rv", F.rand(seed))
    )

    # (c) random availability window generation
    dur_hours = (
        F.col("min_consecutive_hours")
        + F.floor(
            F.rand(seed)
            * F.greatest(
                F.col("max_consecutive_hours") - F.col("min_consecutive_hours"),
                F.lit(1),
            )
        )
    )

    start_upper = F.least(F.lit(17) - dur_hours, F.lit(13))  # 13 = 17 - min_dur(4)
    rand_start_hour = F.floor(F.rand(seed) * F.greatest(start_upper - F.lit(5), F.lit(1))) + F.lit(5)

    avail_raw = (
        grid
        .withColumn("emit_p", F.when(F.col("pref_flag") == True, F.lit(0.9)).otherwise(F.lit(0.4)))
        .withColumn("keep", F.rand(seed) < F.col("emit_p"))
        .where(F.col("keep"))
        .withColumn("dur_h", dur_hours)
        .withColumn(
            "start_ts",
            F.to_timestamp(F.concat_ws(" ", F.col("date"), F.format_string("%02d:00:00", rand_start_hour)))
        )
        .withColumn("end_ts", F.expr("start_ts + INTERVAL 1 HOUR * dur_h"))
        .select(
            F.col("id").alias("employee_id"),
            F.col("date"),
            F.col("start_ts").alias("start_time"),
            F.col("end_ts").alias("end_time"),
        )
    )

    # (d) keep the longest window per employee/day
    avail = (
        avail_raw
        .withColumn("duration_sec", F.col("end_time").cast("long") - F.col("start_time").cast("long"))
        .withColumn("rnk", F.row_number().over(W.partitionBy("employee_id", "date").orderBy(F.desc("duration_sec"))))
        .where(F.col("rnk") == 1)
        .drop("rnk", "duration_sec")
        .withColumn("ID", F.monotonically_increasing_id())
    )

    return avail
