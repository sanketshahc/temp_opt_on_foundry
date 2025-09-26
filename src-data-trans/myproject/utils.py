
# import names
import random 
from pyspark.sql import functions as F
from pyspark.sql import Row
import re
import sys, io
# import logging

# class LoggerIO(io.TextIOBase):
#     def __init__(self, logger=None, level=logging.FATAL):
#         super().__init__()
#         self.logger = logger or logging.getLogger()
#         self.level = level
    
#     def write(self, s):
#         text = s.rstrip("\n")
#         if text:
#             self.logger.log(self.level, text)
#         return len(s)

#     def flush(self):
#         pass

# def activate_my_logger(level=logging.FATAL):
#     logging.addLevelName(60,"NEW")
#     level = 60
#     logging.basicConfig(
#         level=level,
#         format="%(asctime)s %(levelname)-7s %(message)s"
#     )
#     sys.stdout = LoggerIO(logging.getLogger(__name__), level)
 

    
# class MyLogger(logging.Logger):
#     def __init__(self, name, level=logging.DEBUG):
#         super().__init__(name, level)

#     def notice(self, msg, *args, **kwargs):
#         if self.isEnabledFor(logging.DEBUG):
#             self._log(logging.DEBUG, msg, args, **kwargs)

#     # Make it act like a stream for stdout
#     def write(self, msg):
#         msg = msg.rstrip()
#         if msg:
#             self.notice(msg) #expansion empty tuples
    
#     def flush(self,*args):
#         pass

# def activate_my_logger():
#     logging.setLoggerClass(MyLogger)
#     logging.basicConfig(
#         level=logging.DEBUG,
#         format="%(asctime)s %(levelname)-7s %(message)s"
#     )
#     logger = logging.getLogger(__name__)
#     logger.error(f"stuff {type(logger)}")
#     sys.stdout = logger
#     logger.error(f"testing the sys {sys.stdout}")
#     logger.error(f"testing the prop {logger.propagate}")
#     root = logging.getLogger()        # the real root logger
#     root.setLevel(logging.DEBUG)      # allow DEBUG to propagate
#     for h in root.handlers:           # Foundry’s pre-installed handler(s)
#         h.setLevel(logging.DEBUG)     # let them emit DEBUG too

#     print(f"testing the print {sys.stdout}")


def make_email(name):
    x = str(name)
    return str.lower("".join(
        re.findall(r"\b[A-Z]",x))
        +str(random.randint(100,999))
        +"@maildrop.cc"
        )

# def redist(df, column_name):
#     stats = df.agg(
#         F.min(column_name),
#         F.max(column_name),
#         F.stddev(column_name)
#     ).first()
#     smin, smax, stdev = list(stats)
#     r = smax - smin
#     return r * (F.col(column_name) + (F.rand() - F.rand()) * stdev - smin) / (smax - smin)


# def rename_all(ctx, df, column_name, nl=3): #Rename_map is random but fn guaranteed to be consistent to the rename map from given input name....collision probability is ~1/16^nl
#     rename_map_df = ctx.spark_session.createDataFrame(
#         [Row(i, names.get_full_name()) for i in range(total(nl))], schema= ["hash_index", "name"]
#         )
#     hash_index = F.conv(
#         F.md5(
#             F.coalesce(F.col(column_name), F.lit("i")) # impute null names
#             ).substr(-nl, nl), #last 3 digits
#         16, 
#         10
#         )
#     joined_df = df.withColumn("hash_index", hash_index).join(
#         rename_map_df, on="hash_index", how="left"
#         )
#     return joined_df


# def recode_all(df, column_name):
#     return F.md5(F.col(column_name).cast("string")).substr(0, 12)


# def total(nl): return 16**nl - 1 ##Total number of numbers represented in hex space
