import palantir_models as pm
import pandas as pd
from tempfile import TemporaryDirectory
import gurobipy as gp
import os
import logging 
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)


class OptimizerAdapter(pm.ModelAdapter):
    def __init__(self, model, model_binary=None, solution_binary=None):
        self.model = model
        self._model_binary = model_binary
        self._solution_binary = solution_binary
        self._status = "Dummy Model"


    @classmethod
    def api(cls):
        inputs = {
            "df_in": pm.Pandas(columns=[]),
            "param_in": pm.Parameter(type=str, default="default_value")
        }
        outputs = {
            "df_out": pm.Pandas(columns=[])
        }
        return inputs, outputs
                

    @classmethod 
    def load(cls, state_reader: pm.ModelStateReader):
        """
        Default load function has been gutted, due to idiosyncracies with gurobi licensing. load_authenticated must be called when modelinput is brought 
        into a transform.
        """
        with state_reader.open("model_bin.mps", "rb") as model_file:
            model_binary = model_file.read()
        with state_reader.open("solution.sol", "rb") as solution_file:
            solution_binary = solution_file.read()

        return cls(gp.Model("Dummy"), model_binary, solution_binary)


    def load_authenticated(self, env: gp.Env):
        """
        Reads model binary from saved state, copies it to a local known temporary file path, and gurobi's read method 
        reads from path.
        """
        with TemporaryDirectory() as temp_dir:
            new_model_path = os.path.join(temp_dir,"model_bin.mps")
            new_solution_path = os.path.join(temp_dir,"solution.sol")
            with open(new_model_path, "wb") as model_local:
                model_local.write(self.get_model_binary())
            with open(new_solution_path, "wb") as solution_local:
                solution_local.write(self.get_solution_binary())

            log.info(f"Saved model at: {new_model_path}")
            model = gp.read(new_model_path, env=env)
            model.read(new_solution_path)
            model.update()
            model.optimize() #-> capture output....store in model object.make params.txt dynamically named, so just writes new files every training
            self.model = model
            log.info(("model.status.onloadauth",model.status))
            self._status = "Real Model"


    def save(self, state_writer: pm.ModelStateWriter):
        with TemporaryDirectory() as temp_dir:
            model_path = f"{temp_dir}/model_bin.mps"
            solution_path = f"{temp_dir}/solution.sol"
            log.info(("model.status.onsave", self.model.status))
            self.model.write(model_path)
            self.model.write(solution_path)
            state_writer.put_file(model_path)
            state_writer.put_file(solution_path)
            ## TODO add model state handling....like if unsolved, don't write solution...error handle

    def get_model_binary(self): return self._model_binary

    def get_solution_binary(self): return self._solution_binary

    def sort_edges(self, edges):
        # Create a dictionary to map each starting node to its ending node
        start_to_end = dict(edges)
        log.info(('edges',edges))
        start_node = 'depot'
        sorted_edges = []
        current = start_node
        while current in start_to_end:
            next_node = start_to_end[current]
            sorted_edges.append((current, next_node))
            del start_to_end[current]
            current = next_node

        return sorted_edges


    def extract_nodes_from_sorted_edges(self,sorted_edges):
        nodes = [edge[0] for edge in sorted_edges]
        return nodes # Leaving out return to Depot.....


    def merge_final_dataframe(self, df_in, grouped_edges_df):
        # Apply sorting and node extraction functions to each row
        df_in = df_in[["PICK_START", "ORDER_NUMBER"]] #
        df_in = df_in.groupby("ORDER_NUMBER").agg("first").reset_index()
        grouped_edges_df['SortedEdges'] = grouped_edges_df['Edges'].apply(self.sort_edges)
        grouped_edges_df['Nodes'] = grouped_edges_df['SortedEdges'].apply(self.extract_nodes_from_sorted_edges)
        grouped_edges_df = grouped_edges_df.merge(df_in, left_on="O", right_on = "ORDER_NUMBER") 
        gdf = grouped_edges_df.explode('Nodes')
        gdf["Ind"] = gdf.groupby('O').cumcount() + 1
        gdf["Picker"] = gdf["R"].str.replace('_', ' ', regex=True)
        gdf = gdf.drop(columns=['O', 'R', 'Edges', 'SortedEdges']) \
            .rename(columns={
                "PICK_START": "Pick_Date", 
                "ORDER_NUMBER":"Order_Number"
                })
        gdf = gdf.astype({
            "Order_Number" : "string",
            "Pick_Date" : "object", 
            "Nodes" : "string", 
            "Picker" : "string", 
            "Ind" : "int16"
            })
        return gdf
        
    def get_var_list(self, prefix): return [v for v in self.model.getVars() if v.varName.startswith(prefix)]

    def get_single_var_indices(self, var): return var.varName[var.varName.find('[') + 1 : -1].split(',')

    def get_solution_list(self, prefix): return [tuple(self.get_single_var_indices(v)) for v in self.get_var_list(prefix) if v.x] 

    def predict(self, df_in: pm.Pandas, param_in='None'):
        df = pd.DataFrame(self.get_solution_list('y'), columns=['O', 'I', 'J', 'R']) # y is the ijor in model
        df['Edges'] = df[['I','J']].agg(tuple, axis=1)
        df.drop(columns = ['J','I'],inplace=True)
        grouped_edges_df = df.groupby(['O','R']).agg(list).reset_index()
        grouped_edges_df = self.merge_final_dataframe(df_in, grouped_edges_df)
        return  grouped_edges_df
    
    ## TODO Bring in t and/or T solution variables, aiming to get total time per order. Possibly tack on t to oijr. 
    ## change eval function tos to total time / order rather than orders/day
    ## TODO: have a fall back return in case status is dummy (read sol file into api-out format). so basically optional to call the authenticated load. in the original load, have the jason ready togo.