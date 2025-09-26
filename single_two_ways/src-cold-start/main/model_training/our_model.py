import io
import tempfile
import os
import pandas as pd


class GurobiModelWrapper:
    def __init__(self, model, vc_matrix, pick_date):
        """
        This wrapper extracts critical data from the solved gurobi model, 
        like the solutions and constraints, and stores them in a datasrtucture. 
        Gurobi model objects are not serializeable in python, due to some of its
        c-language implementation details. Which leaves us with 3 options, in increasing level of functionality. 
        At most basic, simply to retrieve variables, you could just skip this and write a json object straight to
        the model adapter. At the other end, you could write the model to an mps file, and then reoptimize with a warm start.
        This is only necessary if you need to access key gurobi functionality like re-optimizing, relaxing constraints, etc.
        This is complicated to implement, and you can look at my other optimization repo for this implementation.
        Here we take a middle ground, extracting solution variables and constraints, wrapping it with some
        convenience methods for retrieval, create a separation of concerns, etc.

        Initializes the parser by writing the solution to a temporary file (acting as our IO buffer),
        then parsing the solution file into a dictionary.
        """
        # Create Init Function
        # self.model = model
        # Write the solution to a temporary file.
        self.pick_date = pick_date
        self.matrix = vc_matrix
        assert self.matrix.shape[0] > 0, self.matrix
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.solution_file = os.path.join(tmp_dir, "solution.sol")
            model.write(self.solution_file)
            # Parse the solution file into a dictionary: {varName: value, ...}
            self.solution_dict = self._parse_solution(self.solution_file)


    def _parse_solution(self, file_path):
        """
        Parses a plain text Gurobi solution file.
        Expected file format (one variable per line):
            x[6e7cd7981fd3,148143135229174] 0
            y[0320dd9f18cd,52674fc08348,ababd55bc9cc,148143135229174] 1
            ...
        """
        sol = {}
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Split line by whitespace; expect exactly two parts: variable name and value.
                parts = line.split()
                if len(parts) != 2:
                    continue  # Skip malformed lines.
                varname, value_str = parts
                try:
                    sol[varname] = float(value_str)
                except ValueError:
                    # If conversion fails, skip the variable.
                    continue
        assert len(sol) > 0, sol
        return sol


    def get_solution_list(self, prefix):
        """
        Returns a pandas DataFrame containing the indices of nonzero solution variables
        with names starting with the given prefix.
        
        The variable name format is assumed to be:
            prefix[index1,index2,...,indexN]
        
        For example, for prefix 'y':
            y[0320dd9f18cd,52674fc08348,ababd55bc9cc,148143135229174]
        will extract indices and assign column names ['O', 'I', 'J', 'R'] if the number of indices
        is exactly 4. If the count does not match any predefined expectation, generic column names will be used.
        
        Parameters:
            prefix (str): The prefix to filter variable names.
        
        Returns:
            pd.DataFrame: A DataFrame with one row per nonzero variable and appropriate column names.
        """
        solution_list = []
        for varname, value in self.solution_dict.items():
            if not varname.startswith(prefix):
                continue
            start, end = varname.find('['), varname.rfind(']')
            if start == -1 or end == -1:
                continue
            indices = varname[start + 1:end].split(',')
            indices.append(value)
            solution_list.append(tuple(indices))

        if prefix.startswith('y'):
            expected_cols = {
                'order_number':  'string',
                'item_i':        'string',
                'item_j':        'string',
                'employee_id':   'string',
                'in_trip':       'boolean'
            }
        elif prefix.startswith('x'):
            expected_cols = {
                'order_number':  'string',
                'employee_id':   'string',
                'is_assigned':   'boolean'
            }
        elif prefix.startswith('t'):
            expected_cols = {
                'order_number':  'string',
                'item':          'string',
                'employee_id':   'string',
                'time':          'float64'
            }
        elif prefix.startswith('T'):
            expected_cols = {
                'order_number':  'string',
                'employee_id':   'string',
                'total_time':    'float64'
            }
        else:
            # fallback to generic string columns
            expected_cols = {
                f'index_{i+1}': 'string'
                for i in range(len(solution_list[0]) if solution_list else 0)
            }

        # Build DF
        df = pd.DataFrame(solution_list, columns=list(expected_cols.keys()))

        # One‐step pandas conversion
        df = df.astype(expected_cols)
        return df
