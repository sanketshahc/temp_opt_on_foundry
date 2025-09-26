import palantir_models as pm
import pandas as pd
from palantir_models.serializers import CloudPickleSerializer
import gurobipy as gp
from typing import Any
import ontology_sdk as ont
from .. import utils as U
import traceback as T
from datetime import date
import sys
import logging
log = logging.getLogger(__name__)


class OptimizerAdapter(pm.ModelAdapter):
    @pm.auto_serialize(
        model=CloudPickleSerializer()
    )
    def __init__(self, model):
        log.info("adapter initiated during training")
        self.model = model

    @classmethod
    def api(cls):
        inputs = {
            "df_in": pm.Pandas(columns=[
                pm.ModelApiColumn(name="order_number", type=str, required=False),
                pm.ModelApiColumn(name="pick_date", type=str, required=True),
                pm.ModelApiColumn(name="employee_id", type=str, required=False)
            ])
        }
        outputs = {
            "df_out": pm.Pandas(columns=[
                ("order_number", str),
                ("pick_date", date),
                ("nodes", str),
                ("employee_id", str),
                ("ind", int),
                ("time", float),
            ])
        }
        return inputs, outputs


    def sort_edges(self, edges):
        # Create a dictionary to map each starting node to its ending node
        start_to_end = dict(edges)
        start_node = 'depot'
        sorted_edges = []
        current = start_node
        while current in start_to_end:
            next_node = start_to_end[current]
            sorted_edges.append((current, next_node))
            del start_to_end[current]
            current = next_node

        return sorted_edges

    def extract_nodes_from_sorted_edges(self, sorted_edges):
        nodes = [edge[1] for edge in sorted_edges]
        return nodes  # Leaving out return to Depot.....

    def merge_final_dataframe(self, df_y, df_in):
        cols = set(df_in.columns.tolist()) & set(["order_number","employee_id","pick_date"])
        cols = list(cols)
        df_y = df_y.merge(df_in, how="inner", on=cols)
        # Apply sorting and node extraction functions to each row
        gdf = df_y.explode('nodes')
        gdf["ind"] = gdf.groupby('order_number').cumcount() + 1
        df_t = self.model.get_solution_list('t')
        gdf = gdf.merge(
            df_t,
            how="left",
            left_on=["employee_id", "order_number", "nodes"],
            right_on=["employee_id", "order_number", "item"]
        )
        gdf = gdf.drop(columns=['edges', 'sorted_edges','in_trip', 'item'])
        gdf = gdf.astype({
            "order_number": "string",
            "pick_date": "object",
            "nodes": "string",
            "employee_id": "string",
            "ind": "int16",
            "time": "float",
        })
        return gdf

    
    def vibe_check(self, df):
        dfna = (~df.isna()).sum()
        d = dfna[dfna != 0].index.to_list() #get cols with all vals
        id_options = {"employee_id", "order_number"}
        present_ids = id_options.intersection(d)
        if "pick_date" not in d:
            raise ValueError(
                f"Missing required column 'pick_date', or column values; \
                found {df.columns.tolist()} and within that only {d} has values"
                )
        if len(present_ids) == 0: 
            raise ValueError(
                f"At least one of {id_options} required."
                )
        if len(present_ids) != 1:
            raise ValueError(
                f"Input DF must contain exactly one of {sorted(id_options)}, \
                but found {sorted(present_ids)}."
            )
        df = df[d]
        df["pick_date"] = (
            pd.to_datetime(df[ "pick_date"], errors="coerce")
            .dt.strftime("%Y-%m-%d")
        )
        # 4) Cast the one ID column + pick_date to pandas StringDtype
        for col in d:
            df[col] = df[col].astype("string")

        df = df.replace("", pd.NA).dropna(axis=1, how="all") # prob unnecessary
        df = df.drop_duplicates()
        return df
    

    def predict(self, df_in: pm.Pandas):
        df_y = self.model.get_solution_list('y')  # order, item_, item_, employee_id, in_trip
        df_y = df_y[df_y["in_trip"] == 1]
        df_y['edges'] = df_y[['item_i', 'item_j']].agg(tuple, axis=1)
        df_y.drop(columns=['item_j', 'item_i'], inplace=True)
        df_y_grouped = df_y.groupby(['order_number', 'employee_id']).agg(list).reset_index()
        df_y_grouped['sorted_edges'] = df_y_grouped['edges'].apply(self.sort_edges)
        df_y_grouped['nodes'] = df_y_grouped['sorted_edges'].apply(self.extract_nodes_from_sorted_edges)
        df_y_grouped["pick_date"] = self.model.pick_date.strftime("%Y-%m-%d")
        # fetch the dates, join to df_y, even though orders will have unique, employees will not
        df_in = self.vibe_check(df_in)
        df_y_grouped = self.merge_final_dataframe(df_y_grouped, df_in)
        return df_y_grouped
