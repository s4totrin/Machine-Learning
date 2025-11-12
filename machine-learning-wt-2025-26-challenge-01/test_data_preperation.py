from sklearn.preprocessing import StandardScaler

import polars as pl





df = pl.read_parquet("machine-learning-wt-2025-26-challenge-01/train.parquet", n_rows=100)


df = df.drop(["row_nr","store_and_fwd_flag","improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee", "mta_tax", "has_tipped_over_20"])

time_cols = ["tpep_pickup_datetime","tpep_dropoff_datetime"]


df = df.with_columns([pl.col(c).dt.epoch("ms").alias(c) for c in time_cols])

X_scaled = StandardScaler().fit_transform(df.to_numpy())
df = df.with_columns([pl.Series(name, X_scaled[:, i]) for i, name in enumerate(df.columns)])
df.write_parquet("data_100rows_scaled.parquet")




