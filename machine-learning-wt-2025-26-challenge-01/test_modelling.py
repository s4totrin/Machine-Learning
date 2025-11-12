from sklearn.neighbors import KNeighborsClassifier
import pickle
from tqdm import tqdm
import numpy as np

rng = np.random.default_rng(64)


X = [[0], [1], [2], [3]]
y = [0, 0, 1, 1]

#X = [[0], [1], [2], [3], [1], [1]]
#y = [0, 0, 1, 1, 1, 1]
#y = [1, 1, 0, 0]
neigh = KNeighborsClassifier(n_neighbors=4, weights='distance', p=2, n_jobs=-1, algorithm='ball_tree') # leaf_size = 100
neigh = neigh.fit(X, y)

X_2 = [[0.8],[1.5],[2.1],[2.1],[1.9],[1.9]]
X_2 = [[1],[1.5]]
#print(neigh.predict(X_2))

#print(neigh.predict_proba([[0.9],[1.3]]))

predictions = neigh.predict_proba(X_2)
for pred in tqdm(predictions):
    print(pred)
    if pred[np.argmax(pred)] >= 0.9:
        print('value greater', pred[np.argmax(pred)], np.argmax(pred))
    out = rng.choice([0,1], p=pred)
    print("out: ", out)


# Save
with open("knn_model.pkl", "wb") as f:
    pickle.dump(neigh, f)

# Load
with open("knn_model.pkl", "rb") as f:
    loaded_clf = pickle.load(f)

print(loaded_clf.predict([[0.9], [1.5]]))
print(loaded_clf.predict_proba([[0.9], [1.5]]))