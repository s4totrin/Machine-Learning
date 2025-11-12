import polars as pl




df = pl.read_parquet("machine-learning-wt-2025-26-challenge-01/train.parquet", n_rows=100)


df = df.drop(["row_nr","store_and_fwd_flag","improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee", "mta_tax"])

time_cols = ["tpep_pickup_datetime","tpep_dropoff_datetime"]


df = df.with_columns([pl.col(c).dt.epoch("ms").alias(c) for c in time_cols])

df.write_parquet("data_100rows_transformed.parquet")


