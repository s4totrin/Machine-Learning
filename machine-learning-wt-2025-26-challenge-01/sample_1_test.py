import pickle
import numpy as np
import polars as pl
from tqdm import tqdm

rng = np.random.default_rng(64)
print("start")
def predict_proba_in_batches(model, X, batch=10_000):
    for i in tqdm(range(0, X.shape[0], batch)):
        Xi = np.ascontiguousarray(X[i:i+batch])
        probs = model.predict_proba(Xi)
        for p in probs:
            yield p



print("start")
with open("sample_100nn_100leaf_model.pkl", "rb") as f:
    loaded_clf = pickle.load(f)
neigh = loaded_clf
print("start")
X_2 = np.load("X_2_scaled_f32.npy", mmap_mode="r")

classes = neigh.classes_

outs = []
predictions = predict_proba_in_batches(neigh, X_2, batch=10_000)

for pred in tqdm(predictions, total=X_2.shape[0]):
    if pred[np.argmax(pred)] >= 0.8:
        out = classes[np.argmax(pred)]            # map index -> label
    else:
        out = rng.choice(classes, p=pred)
    outs.append(int(out))





pl.DataFrame({"has_tipped_over_20": outs}).with_row_index("row_nr").write_csv("sample_1_submission.csv")

