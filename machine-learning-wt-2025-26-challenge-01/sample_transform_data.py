from sklearn.preprocessing import StandardScaler
import polars as pl
import numpy as np, pickle

df = pl.read_parquet("machine-learning-wt-2025-26-challenge-01/train.parquet")
df_2 = pl.read_parquet("machine-learning-wt-2025-26-challenge-01/test.parquet")



y = df.select("has_tipped_over_20").to_numpy().ravel()


df = df.drop(["row_nr","store_and_fwd_flag","improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee", "mta_tax", "has_tipped_over_20"])
df_2 = df_2.drop(["row_nr","store_and_fwd_flag","improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee", "mta_tax"])

time_cols = ["tpep_pickup_datetime","tpep_dropoff_datetime"]


df = df.with_columns([pl.col(c).dt.epoch("ms").alias(c) for c in time_cols])
df_2 = df_2.with_columns([pl.col(c).dt.epoch("ms").alias(c) for c in time_cols])

scaler = StandardScaler().fit(df.to_numpy())
X_scaled  = scaler.transform(df.to_numpy()).astype(np.float32)
X_2_scaled = scaler.transform(df_2.to_numpy()).astype(np.float32)


rng = np.random.default_rng(64)


X = X_scaled
y = y

np.save("X_scaled_f32.npy", X_scaled)
np.save("X_2_scaled_f32.npy", X_2_scaled)
np.save("Y_f32.npy", y)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

X = np.load("X_2_scaled_f32.npy", mmap_mode="r")
print(X.shape[0], X.shape[1])  
X = np.load("X_scaled_f32.npy", mmap_mode="r")
print(X.shape[0], X.shape[1])
Y = np.load("Y_f32.npy", mmap_mode="r")
print(Y.shape[0])