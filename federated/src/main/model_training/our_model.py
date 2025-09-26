import io
import tempfile
import os
import pandas as pd
import logging
import gurobipy as gp
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)


class GurobiModelWrapper:
    """
    Lightweight wrapper for the employees availability-selection MILP.

    Expected model variables:
      - x[ID] ∈ {0,1} : select availability window with unique integer ID
      - (optional others, e.g., u[date] slacks — ignored here)

    Required columns in `avail_df` (pandas DataFrame):
      ['employee_id','date','start_time','end_time','ID','hours_win']
    """

    def __init__(self, model, avail_df: pd.DataFrame):
        
        assert isinstance(avail_df, pd.DataFrame), "avail_df must be a pandas DataFrame"
        required = {"employee_id", "date", "start_time", "end_time", "ID", "hours_win"}
        missing = required - set(avail_df.columns)
        assert not missing, f"avail_df missing required columns: {missing}"
        assert len(avail_df) > 0, "avail_df is empty"
        self.status = model.Status
        self._avail_df = avail_df.copy()
        self._solution_dict = {}

        # Normalize types a bit (safe if already proper)
        df = self._avail_df
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["start_time"] = pd.to_datetime(df["start_time"])
        df["end_time"] = pd.to_datetime(df["end_time"])
        df["ID"] = df["ID"].astype("int64")
        df["hours_win"] = df["hours_win"].astype(float)

        # after model.optimize() returns infeasible
        if self.status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
            model.computeIIS()
            # model.write("model.lp")   # full model for inspection
            # model.write("model.ilp")  # IIS report; open this in a text editor

            # Programmatic dump of IIS members:
            constrs = model.getConstrs()
            iis_constrs = [c.ConstrName for c in constrs if c.IISConstr]
            log.info("IIS constraints:", iis_constrs)

            # Bounds and indicator constraints (if any)
            vars_ = model.getVars()
            iis_lb = [v.VarName for v in vars_ if v.IISLB]
            iis_ub = [v.VarName for v in vars_ if v.IISUB]
            log.info("IIS LB vars:", iis_lb)
            log.info("IIS UB vars:", iis_ub)

            # Now you know which named constraints are the culprits.
            raise RuntimeError(f"Infeasible (status={self.status}). See model.ilp and the IIS prints above.")
        
        # Persist solution and parse
        with tempfile.TemporaryDirectory() as tmp:
            sol_path = os.path.join(tmp, "solution.sol")
            log.info(f"Writing model solution to {sol_path}")
            model.write(sol_path)
            self._solution_dict = self._parse_solution(sol_path)

        assert len(self._solution_dict) > 0, "Parsed solution is empty"
        self._selected_ids = self._extract_selected_ids()
        log.info(f"Extracted {len(self._selected_ids)} selected window IDs")

    # ---------- internals ----------

    def _parse_solution(self, path: str) -> dict:
        """Parse Gurobi .sol into {varname: float(value)}."""
        out = {}
        with open(path, "r") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 2:
                    continue
                name, val = parts
                try:
                    out[name] = float(val)
                except ValueError:
                    continue
        return out


    def _extract_selected_ids(self, threshold: float = 0.5) -> set[int]:
        """Return set of ID where assign[ID] > threshold."""
        sel: set[int] = set()
        for name, v in self._solution_dict.items():
            if not name.startswith("assign[") or v <= threshold:
                continue
            lb, rb = name.find("["), name.rfind("]")
            if lb == -1 or rb == -1:
                continue
            token = name[lb + 1 : rb]
            try:
                sel.add(int(token))
            except Exception:
                try:
                    sel.add(int(float(token)))
                except Exception:
                    # skip non-integer IDs
                    continue
        return sel

    # ---------- public API ----------

    def get_selected_ids(self) -> set[int]:
        """Set of selected availability IDs (x[ID] == 1)."""
        return set(self._selected_ids)


    def selected_assignments_df(self) -> pd.DataFrame:
        """
        Optimized assignments for all selected windows, schema:
          ['employee_id','date','start_time','end_time','ID']
        """
        cols = ["employee_id", "date", "start_time", "end_time", "ID"]
        if not self._selected_ids:
            return pd.DataFrame(columns=cols)
        df = self._avail_df[self._avail_df["ID"].isin(self._selected_ids)][cols].copy()
        # ensure types
        if len(df):
            df["date"] = pd.to_datetime(df["date"]).dt.date
            df["start_time"] = pd.to_datetime(df["start_time"])
            df["end_time"] = pd.to_datetime(df["end_time"])
            df["ID"] = df["ID"].astype("int64")
        return df


    def total_selected_hours(self) -> float:
        """Sum of hours_win over all selected windows (all dates)."""
        if not self._selected_ids:
            return 0.0
        return float(
            self._avail_df.loc[self._avail_df["ID"].isin(self._selected_ids), "hours_win"]
            .astype(float)
            .sum()
        )


    def total_selected_hours_for(self, date) -> float:
        """Sum of hours_win over selected windows for a specific date (e.g., 'today')."""
        if not self._selected_ids:
            return 0.0
        mask = (self._avail_df["ID"].isin(self._selected_ids)) & (self._avail_df["date"] == pd.to_datetime(date).date())
        return float(self._avail_df.loc[mask, "hours_win"].astype(float).sum())


    def vars_df(self, prefix: str) -> pd.DataFrame:
        """
        Dump nonzero variables starting with `prefix`.
        - For 'x' you get ['ID','value'].
        - Otherwise ['var','value'].
        """
        rows = []
        for name, v in self._solution_dict.items():
            if not name.startswith(prefix):
                continue
            if "[" in name and "]" in name:
                tok = name[name.find("[")+1:name.rfind("]")]
                try:
                    idx = int(tok)
                except Exception:
                    try:
                        idx = int(float(tok))
                    except Exception:
                        idx = tok
                rows.append((idx, v))
            else:
                rows.append((name, v))

        if prefix == "x":
            df = pd.DataFrame(rows, columns=["ID", "value"]) if rows else pd.DataFrame(columns=["ID", "value"])
            if len(df):
                try:
                    df["ID"] = df["ID"].astype("int64")
                except Exception:
                    pass
            return df

        return pd.DataFrame(rows, columns=["var", "value"]) if rows else pd.DataFrame(columns=["var", "value"])
