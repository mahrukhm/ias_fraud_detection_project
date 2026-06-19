import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("C:/Users/mahru/Downloads/AIML Dataset.csv")
# print(df.isnull().sum())
fraud_rate= df['isFraud'].mean()
# print(f"Fraud rate: {fraud_rate:.4%}")
# print(df["isFraud"].value_counts())
# print(df.groupby('type')['isFraud'].sum())
# Drop columns that would hurt the model or leak the answer.
df = df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"])
df['errorBalanceOrig']= df['oldbalanceOrg']-df['amount']-df['newbalanceOrig']
df['errorBalancedest']= df['oldbalanceDest'] + df['amount']- df['newbalanceDest']
# print(df.columns.tolist())
# print(df[["errorBalanceOrig", "errorBalancedest"]].describe())
df = pd.get_dummies(df, columns=["type"], prefix="type")

# get_dummies creates True/False columns; convert them to integers 1/0.
bool_cols = df.select_dtypes(include="bool").columns
df[bool_cols] = df[bool_cols].astype(int)

# print(df.columns.tolist())
# y = the answer the model predicts (1 = fraud, 0 = legit)
y = df["isFraud"]

# step = the clock — kept aside for the time split, NOT used as a feature
step = df["step"]

# X = everything the model learns from (drop the answer and the clock)
X = df.drop(columns=["isFraud", "step", "errorBalanceOrig", "errorBalancedest"])

# print("Number of features:", X.shape[1])
# print("Features:", X.columns.tolist())
from sklearn.preprocessing import StandardScaler

# --- TIME-BASED SPLIT: train on the past, test on the future ---
# Find the step value that sits at the 80% mark of the timeline.
cutoff = step.quantile(0.80)

# Rows at or before the cutoff = "past" = training data.
# Rows after the cutoff = "future" = test data.
train_mask = step <= cutoff
test_mask = step > cutoff

X_train = X[train_mask]
X_test = X[test_mask]
y_train = y[train_mask]
y_test = y[test_mask]

# print(f"Cutoff at step {cutoff:.0f}")
# print(f"Train: {len(X_train):,} rows, {y_train.mean():.4%} fraud")
# print(f"Test : {len(X_test):,} rows, {y_test.mean():.4%} fraud")

# --- SCALE: fit on training data ONLY, then apply to both ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# print("Scaling done. Shapes:", X_train_scaled.shape, X_test_scaled.shape)
from sklearn.ensemble import RandomForestClassifier

# Create the model.
# n_estimators=100 : build 100 decision trees and let them vote.
# class_weight="balanced" : CRUCIAL for imbalanced data — tells the model to
#     pay proportionally more attention to the rare fraud class, so it can't
#     just lazily predict "not fraud" for everything.
# n_jobs=-1 : use all CPU cores (this is 5M rows, so we want the speed).
# random_state=42 : reproducible results (same trees every run).
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

# Train it on the PAST data only.
print("Training... (this may take a few minutes on 5M rows)")
model.fit(X_train_scaled, y_train)
print("Training complete.")
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

# Get predictions on the FUTURE (test) data the model has never seen.
y_pred = model.predict(X_test_scaled)

# Also get the model's fraud PROBABILITY for each transaction (0 to 1).
# [:, 1] picks the probability of class 1 (fraud).
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# The confusion matrix: the four possible outcomes.
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Precision, recall, F1 for each class.
print("\nClassification report:")
print(classification_report(y_test, y_pred, digits=4))

# PR-AUC: the single best summary metric for imbalanced fraud detection.
print(f"PR-AUC (average precision): {average_precision_score(y_test, y_proba):.4f}")

from sklearn.metrics import recall_score
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# --- Speed fix 1: work from a SAMPLE of the training data, not all 5M rows ---
# We keep ALL the fraud (it's rare and precious) and a slice of the legit rows.
rng = np.random.default_rng(42)
train_fraud_idx = np.where(y_train.to_numpy() == 1)[0]
train_legit_idx = np.where(y_train.to_numpy() == 0)[0]
# Keep all fraud + 200k random legit rows as the starting knowledge base.
keep_legit = rng.choice(train_legit_idx, size=200_000, replace=False)
base_idx = np.concatenate([train_fraud_idx, keep_legit])

base_X = X_train_scaled[base_idx]
base_y = y_train.to_numpy()[base_idx]
print(f"Sampled training base: {len(base_X):,} rows ({base_y.mean():.3%} fraud)")

# --- Stream setup ---
X_stream = X_test_scaled
y_stream = y_test.to_numpy()
n_batches = 10
batch_size = len(X_stream) // n_batches

# --- Speed fix 2: fewer trees during the loop (50 instead of 100) ---
def fresh_model():
    return RandomForestClassifier(
        n_estimators=50, class_weight="balanced", n_jobs=-1, random_state=42
    )

# Accumulate as NUMPY arrays (not Python lists) — memory-efficient.
acc_X = base_X.copy()
acc_y = base_y.copy()

adaptive_model = fresh_model()
adaptive_model.fit(acc_X, acc_y)

static_recalls, adaptive_recalls = [], []

for i in range(n_batches):
    start = i * batch_size
    end = start + batch_size if i < n_batches - 1 else len(X_stream)
    Xb, yb = X_stream[start:end], y_stream[start:end]
    if yb.sum() == 0:
        continue

    # Both models predict the SAME batch first (fair comparison).
    static_recalls.append(recall_score(yb, model.predict(Xb)))
    adaptive_recalls.append(recall_score(yb, adaptive_model.predict(Xb)))

    # Adaptive model learns from this batch — numpy stacking, not Python lists.
    acc_X = np.vstack([acc_X, Xb])
    acc_y = np.concatenate([acc_y, yb])
    adaptive_model = fresh_model()
    adaptive_model.fit(acc_X, acc_y)

    print(f"Batch {i+1}: static={static_recalls[-1]:.3f}  adaptive={adaptive_recalls[-1]:.3f}")

print("\nMean static recall  :", round(np.mean(static_recalls), 3))
print("Mean adaptive recall:", round(np.mean(adaptive_recalls), 3))
import joblib

joblib.dump(model, "baseline_model.pkl")
joblib.dump(adaptive_model, "adaptive_model.pkl")
joblib.dump(scaler, "scaler.pkl")
np.save("static_recalls.npy", np.array(static_recalls))
np.save("adaptive_recalls.npy", np.array(adaptive_recalls))
print("All artefacts saved.")