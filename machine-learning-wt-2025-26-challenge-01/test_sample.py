from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import pickle
import numpy as np
import polars as pl
from tqdm import tqdm

df = pl.read_parquet("machine-learning-wt-2025-26-challenge-01/train.parquet", n_rows=1000)
df_2 = pl.read_parquet("machine-learning-wt-2025-26-challenge-01/test.parquet", n_rows=100)
#df_2 = pl.read_parquet("machine-learning-wt-2025-26-challenge-01/test.parquet").sample(n=100, shuffle=True)


y = df.select("has_tipped_over_20")


df = df.drop(["row_nr","store_and_fwd_flag","improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee", "mta_tax", "has_tipped_over_20"])
df_2 = df_2.drop(["row_nr","store_and_fwd_flag","improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee", "mta_tax"])

time_cols = ["tpep_pickup_datetime","tpep_dropoff_datetime"]


df = df.with_columns([pl.col(c).dt.epoch("ms").alias(c) for c in time_cols])

X_scaled = StandardScaler().fit_transform(df.to_numpy())
X_2_scaled = StandardScaler().fit_transform(df_2.to_numpy())


rng = np.random.default_rng(64)


X = X_scaled
y = y


neigh = KNeighborsClassifier(n_neighbors=100, weights='distance', p=2, n_jobs=-1, algorithm='ball_tree', leaf_size= 100) # leaf_size = 100
neigh = neigh.fit(X, y)

X_2 = X_2_scaled
#print(neigh.predict(X_2))

#print(neigh.predict_proba([[0.9],[1.3]]))

outs = []
predictions = neigh.predict_proba(X_2)
for pred in tqdm(predictions):
    print(pred)
    if pred[np.argmax(pred)] >= 0.8:
        print('value greater', pred[np.argmax(pred)])
        out = np.argmax(pred)
    else:
        out = rng.choice([0,1], p=pred)
    outs.append(int(out))
    print("out: ", out)

print(outs)

pl.DataFrame({"has_tipped_over_20": outs}).with_row_index("row_nr").write_csv("preds.csv")

# Save
with open("knn_model.pkl", "wb") as f:
    pickle.dump(neigh, f)

# Load
with open("knn_model.pkl", "rb") as f:
    loaded_clf = pickle.load(f)

#print(loaded_clf.predict([[0.9], [1.5]]))
#print(loaded_clf.predict_proba([[0.9], [1.5]]))







#df = df.with_columns([pl.Series(name, X_scaled[:, i]) for i, name in enumerate(df.columns)])
#df.write_parquet("test_data_100rows_scaled.parquet")



