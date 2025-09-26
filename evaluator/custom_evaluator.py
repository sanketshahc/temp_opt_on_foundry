from dataclasses import dataclass
from typing import List, Optional
from foundry_ml_metrics.evaluation import ComputedMetricValue, Evaluator, Field
from pyspark.sql import DataFrame
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt 
 
## TODO move to application layer
    # def _picker_utilization(self,metrics, df):
## Plot remaining capacity of each picker (scheduled time) (essentially, cap-pickting time for each)


@dataclass
class LascoEvaluator(Evaluator):
    """
    :display-name: Lasco Evaluator
    :description: Compare optimized vs. historical picker performance with calibrated scaling.
    
    What this does
    
    1) Aggregate to **per-order totals with SUM** (historical & optimized).
    2) Calibrate a scalar k on **single-item orders**:
       SINGLE = exactly **2 lines** (depot + 1 real item) in your input → k = median(h/o).
    3) Scale optimized times: t_opt_scaled = k * t_opt.
    4) Place each scaled optimized time in the **historical** distribution to get percentile ranks.
    5) Emit shifts/plots + per-picker summaries.

    Assumptions
    
    • Input times use the **same units** (U) on both sides (e.g., hours). Convert upstream if needed.  
    • Your single-item orders include a depot line; hence SINGLE ⇒ line_count == 2.  
    • Per-order duration = **SUM** of line durations, not MAX.

    Metrics
    
    Calibration (diagnostics)
    :metric k_median:
        Median ratio (t_hist / t_opt) on SINGLE orders (line_count == 2).
    :metric k_mean:
        Mean ratio (t_hist / t_opt) on SINGLE orders (line_count == 2).

    Distribution comparison
    :metric Estimated Median Percentile Shift (points):
        50 - p, where p is the historical percentile of the optimized **median** (after scaling).
        Positive = faster; e.g., +20 ⇒ opt median sits at the 30th historical percentile.
    :metric Band Shifts (points from band midpoint):
        Quintile bands 0–20, 20–40, …, 80–100; for each band with midpoint m, report m - mean(percentiles_in_band).
        Positive = faster than the band’s historical center.
    :metric Band Shift Chart:
        Bar chart of inter-quintile band shifts (centered on each band midpoint).
    :metric Distribution Shift Plot:
        Area plot of scaled optimized (red) vs historical (blue). Red below blue in the middle band indicates faster optimized picks.
    :metric Percentile Shift Curve:
        Line plot of shifts at target percentiles [10, 30, 50, 70, 90] (positive = faster).

    Per-picker summaries (optimized side)
    :metric Average Orders per Picker:
        Mean orders assigned per picker.
    :metric Estimated Average Total time per Picker:
        Mean total picking time per picker (units U).
    :metric Estimated Average time per Order per Picker:
        Bar chart of average pick time per order per picker.
    :metric Total Orders per Picker:
        Histogram of orders per picker.
    :metric Total Time per Picker:
        Histogram of total time per picker.

    Required columns
    
    - time_to_pick (float): historical per-line or per-order duration (units U)
    - time         (float): optimized per-line or per-order  duration (units U)
    - order_number (str)  : unique order ID
    - employee_id  (int)  : picker ID
    """

    def apply_spark(self, df: DataFrame) -> List[ComputedMetricValue]:
        df = df.toPandas()
        metrics: List[ComputedMetricValue] = []
        self._compare_picking_time_distributions(metrics, df)
        self._average_per_picker(metrics, df)
        self._total_per_picker_histogram(metrics, df)
        return metrics

    def _compare_picking_time_distributions(self, metrics: List[ComputedMetricValue], df: pd.DataFrame) -> None:
        # ---------- per-order totals & line counts ----------
        df_lines = df[["order_number", "time_to_pick", "time"]].copy()

        line_counts = (
            df_lines.groupby("order_number")
                    .size()
                    .rename("line_count")
                    .reset_index()
        )

        # TOTAL per order (sum), not max
        df_orders = (
            df_lines.groupby("order_number")
                    .agg(time_to_pick=("time_to_pick", "max"),
                         time=("time", "max"))
                    .reset_index()
                    .merge(line_counts, on="order_number", how="left")
        )

        historical_s = df_orders["time_to_pick"].to_numpy(dtype=float)  # units U
        optimized_s  = df_orders["time"].to_numpy(dtype=float)          # units U
        line_count   = df_orders["line_count"].to_numpy()
        N = len(historical_s)
        assert N > 0, "No orders found"

        # ---------- k from SINGLE-item (line_count == 2, depot + 1 item) ----------
        k = self._estimate_scale_single_item(historical_s, optimized_s, line_count)
        metrics.append(ComputedMetricValue(metric_name="k_median", metric_value=k))
        # also log mean ratio for visibility
        k_mean = getattr(self, "_k_mean_last", None)
        if k_mean is not None:
            metrics.append(ComputedMetricValue(metric_name="k_mean", metric_value=k_mean))

        # ---------- scale optimizer ----------
        opt_scaled = optimized_s * k

        # ---------- percentile ranks (hist space) ----------
        hist_sorted = np.sort(historical_s)
        percentiles = np.searchsorted(hist_sorted, opt_scaled, side="right") / N
        sorted_pct  = np.sort(percentiles) * 100.0  # 0..100

        # ---------- Median shift ----------
        idx50        = int(np.round(0.50 * (N - 1)))
        actual50     = float(sorted_pct[idx50])
        median_shift = 50.0 - actual50
        metrics.append(ComputedMetricValue(
            metric_name="Estimated Median Percentile Shift (points)",
            metric_value=median_shift
        ))

        # ---------- Band shifts (centered on each band’s midpoint) ----------
        bands = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
        band_labels, band_shifts = [], []
        for low, high in bands:
            i = int(np.round(low  / 100 * (N - 1)))
            j = int(np.round(high / 100 * (N - 1))) + 1
            band_avg_pct = float(sorted_pct[i:j].mean())
            mid          = 0.5 * (low + high)
            band_shift   = mid - band_avg_pct      # centered on band midpoint
            label        = f"{low}–{high}%"
            band_labels.append(label)
            band_shifts.append(band_shift)
            metrics.append(ComputedMetricValue(
                metric_name=f"{label} Band Shift (pts from band midpoint)",
                metric_value=band_shift
            ))

        fig_band, ax_band = plt.subplots()
        ax_band.bar(band_labels, band_shifts)
        ax_band.axhline(0, color="grey", linestyle="--")
        ax_band.set_title("Inter-Quintile Band Shifts (centered)")
        ax_band.set_xlabel("Optimizer Percentile Band (hist space)")
        ax_band.set_ylabel("Shift (points from band midpoint)")
        plt.setp(ax_band.get_xticklabels(), rotation=45, ha="right")
        metrics.append(ComputedMetricValue(metric_name="Band Shift Chart", metric_value=fig_band))
        plt.close(fig_band)

        # ---------- Distribution overlay ----------
        fig1, ax1 = plt.subplots()
        x = np.arange(N)
        ax1.fill_between(x, np.sort(opt_scaled),   step="mid", alpha=0.4, color="red",  label="Optimized (scaled)")
        ax1.fill_between(x, np.sort(historical_s), step="mid", alpha=0.4, color="blue", label="Historical")
        ax1.axhline(float(np.median(historical_s)), color="blue", linestyle="--", label="Hist Median")
        ax1.axhline(float(np.median(opt_scaled)),   color="red",  linestyle="--", label="Opt Median")
        ax1.set_title("Distribution Shift (units U)")
        ax1.set_xlabel("Order index (sorted)")
        ax1.set_ylabel("Time (U)")
        ax1.legend()
        metrics.append(ComputedMetricValue(metric_name="Distribution Shift Plot", metric_value=fig1))
        plt.close(fig1)

        # ---------- Percentile-shift curve ----------
        targets = [10, 30, 50, 70, 90]
        vals = []
        for tgt in targets:
            idx    = int(np.clip(round(tgt / 100 * (N - 1)), 0, N - 1))
            actual = float(sorted_pct[idx])
            vals.append(tgt - actual)
        fig2, ax2 = plt.subplots()
        ax2.plot(targets, vals, marker="o")
        ax2.axhline(0, color="grey", linestyle="--")
        ax2.set_title("Percentile Shift Curve (positive = faster)")
        ax2.set_xlabel("Target historical percentile")
        ax2.set_ylabel("Shift (pts)")
        metrics.append(ComputedMetricValue(metric_name="Percentile Shift Curve", metric_value=fig2))
        plt.close(fig2)

    def _average_per_picker(self, metrics: List[ComputedMetricValue], df: pd.DataFrame) -> None:
        # per-order totals (optimized), then per-picker totals
        tmp = (
            df.groupby("order_number")
              .agg(employee_id=("employee_id", "first"),
                   time=("time", "sum"))
              .reset_index()
              .groupby("employee_id")
              .agg(orders=("order_number", "count"),
                   total_time=("time", "sum"))
              .reset_index()
        )

        metrics.append(ComputedMetricValue(
            metric_name="Average Orders per Picker",
            metric_value=float(tmp["orders"].mean()) if not tmp.empty else 0.0
        ))
        metrics.append(ComputedMetricValue(
            metric_name="Estimated Average Total time per Picker",
            metric_value=float(tmp["total_time"].mean()) if not tmp.empty else 0.0
        ))

        if not tmp.empty:
            fig, ax = plt.subplots()
            tmp["time_per_order"] = tmp["total_time"] / tmp["orders"].clip(lower=1)
            ax.bar(x=tmp["employee_id"].astype(str), height=tmp["time_per_order"])
            ax.set_title("Estimated Average time per Order per Picker")
            ax.set_xlabel("Employee ID")
            ax.set_ylabel("Time per Order (U)")
            metrics.append(ComputedMetricValue(
                metric_name="Estimated Average time per Order per Picker",
                metric_value=fig,
            ))
            plt.close(fig)

    def _total_per_picker_histogram(self, metrics: List[ComputedMetricValue], df: pd.DataFrame) -> None:
        """
        Generate histograms of total orders and total picking time per picker.
        """
        tmp = (
            df.groupby("order_number")
              .agg(employee_id=("employee_id", "first"),
                   time=("time", "sum"))
              .reset_index()
              .groupby("employee_id")
              .agg(orders=("order_number", "count"),
                   total_time=("time", "sum"))
              .reset_index()
        )
        if tmp.empty:
            return

        fig1, ax1 = plt.subplots()
        ax1.bar(x=tmp["employee_id"].astype(str), height=tmp["orders"])
        ax1.set_title("Total Orders per Picker")
        ax1.set_xlabel("Employee ID")
        ax1.set_ylabel("Order Count")
        metrics.append(ComputedMetricValue(metric_name="Total Orders per Picker", metric_value=fig1))
        plt.close(fig1)

        fig2, ax2 = plt.subplots()
        ax2.bar(x=tmp["employee_id"].astype(str), height=tmp["total_time"])
        ax2.set_title("Total Time per Picker")
        ax2.set_xlabel("Employee ID")
        ax2.set_ylabel("Total Time (U)")
        metrics.append(ComputedMetricValue(metric_name="Total Time per Picker", metric_value=fig2))
        plt.close(fig2)

    # ---- helpers ----

    def _estimate_scale_single_item(
        self,
        hist_times: np.ndarray,
        opt_times: np.ndarray,
        line_count: np.ndarray
    ) -> float:
        """
        k from SINGLE-item orders **with depot row present**.

        SINGLE definition
        -----------------
        SINGLE = exactly **2 lines** per order (1 depot + 1 real item), so:
            mask = (line_count == 2)
            k = median( t_hist / t_opt ) over mask

        Returns
        -------
        float : median ratio k

        Raises
        ------
        AssertionError if no valid SINGLE rows or pairs exist.
        """
        mask = (line_count == 2)
        assert np.any(mask), "No single-item (depot+1) orders found for k estimation"

        h = np.asarray(hist_times[mask], dtype=float)
        o = np.asarray(opt_times[mask],  dtype=float)
        valid = np.isfinite(h) & np.isfinite(o) & (h > 0) & (o > 0)
        assert np.any(valid), "No valid positive pairs for k estimation"

        ratios = h[valid] / o[valid]
        # store mean for logging; use median for k
        self._k_mean_last = float(np.mean(ratios))
        return float(np.median(ratios))


########
# Reference below Provided by Palantir
########

# @dataclass
# class ExampleEvaluator(Evaluator):
#     """
#     :display-name: Example Evaluator
#     :description: Template custom evaluator library.

#     :param inference_field: The field in the inference dataset that contains the model predictions
#     :param actual_field: The field in the inference dataset that contains the ground truth values
#     :param integer_parameter: A required integer param
#     :param probability_field: An optional field in the inference dataset that contains the model prediction probabilities

#     :metric Row Count: The number of rows in the inference dataset
#     :metric Accuracy: Accuracy
#     :metric ROC: ROC curve
#     """

#     inference_field: Field[int]                     # This will be required to be an integer column
#     actual_field: Field[int]                        # This will be required to be an integer column

#     integer_parameter: int                          # This will be required to be an integer value

#     probability_field: Optional[Field[int]] = None  # This can optionally be an integer column

#     def apply_spark(self, df: DataFrame) -> List[ComputedMetricValue]:
#         """
#         Metrics computation logic for a pandas dataframe.
#         :param df: The Spark DataFrame to compute metrics on
#         :return: a list of computed metric values
#         """
#         metrics = []

#         # Append numeric metric values computed from df
#         self._add_numeric_metrics_spark(metrics, df)

#         # Append numeric metric values computed from df as a pandas DataFrame
#         # Note: toPandas will fail if the entire dataframe does not fit in memory
#         self._add_numeric_metrics_pandas(metrics, df.toPandas())

#         # Append metric values that are charts
#         self._add_roc_chart_metrics(metrics, df)

#         return metrics


#     def _add_numeric_metrics_pandas(
#         self,
#         metrics: List[ComputedMetricValue],
#         df: pd.DataFrame,
#     ):
#         """
#         Append numeric metric values computed from the Pandas DataFrame to the metrics list

#         :param metrics: the spark dataframe
#         :param df: The Spark DataFrame to compute metrics on
#         """
#         num_correct_matches = len(
#             df[df[self.inference_field.name] == df[self.actual_field.name]]
#         )
#         accuracy = num_correct_matches / len(df)
#         accuracy_metric_value = ComputedMetricValue(
#             metric_name="Accuracy",
#             metric_value=accuracy,
#         )
#         metrics.append(accuracy_metric_value)

#     def _add_roc_chart_metrics(
#         self,
#         metrics: List[ComputedMetricValue],
#         df: DataFrame,
#         row_limit=200,
#     ):
#         """
#         Append numeric metric values computed from the Pandas DataFrame to the metrics list

#         :param metrics: the spark dataframe
#         :param df: The Spark DataFrame to compute metrics on
#         """
#         if self.probability_field is not None:
#             import matplotlib.pyplot as plt
#             from sklearn.metrics import RocCurveDisplay

#             df = df.limit(row_limit)  # This is limited so the collection does not crash
#             y_pred = df.select(self.probability_field.name).rdd.keys().collect()
#             y_true = df.select(self.actual_field.name).rdd.keys().collect()

#             display = RocCurveDisplay.from_predictions(y_true, y_pred)
#             pyplot_figure: plt.Figure = display.figure_

#             roc_metric_value = ComputedMetricValue(
#                 metric_name="ROC",
#                 metric_value=pyplot_figure,
#             )
#             metrics.append(roc_metric_value)