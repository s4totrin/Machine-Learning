from sklearn.neighbors import KNeighborsClassifier
import pickle
import numpy as np

X = np.load("X_scaled_f32.npy", mmap_mode="r")
y = np.load("Y_f32.npy", mmap_mode="r")

neigh = KNeighborsClassifier(n_neighbors=100, weights='distance', p=2, n_jobs=-1, algorithm='ball_tree', leaf_size= 100)
neigh = neigh.fit(X, y)

# Save
with open("sample_100nn_100leaf_model.pkl", "wb") as f:
    pickle.dump(neigh, f)






