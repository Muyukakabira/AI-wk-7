# ----- Cell 1: Environment setup -----
# Run this cell once to install dependencies (comment out if already installed)
!pip install aif360==0.6.0 pandas matplotlib scikit-learn

# ----- Cell 2: Imports -----
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# aif360 imports
from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.inprocessing import AdversarialDebiasing
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, accuracy_score

# For notebook display
%matplotlib inline

# ----- Cell 3: Load COMPAS dataset (aif360) -----
data_orig = CompasDataset()  # default loader from aif360
# if you prefer to load from CSV, replace the above with pd.read_csv(...) and convert to BinaryLabelDataset

# Quick look
print(data_orig.feature_names)
print("Number of instances:", data_orig.features.shape[0])

# ----- Cell 4: Baseline metrics by protected attribute (race) -----
privileged_groups = [{'race': 1}]   # aif360 COMPAS uses race=1 for caucasian by default
unprivileged_groups = [{'race': 0}] # non-caucasian
metric_orig = BinaryLabelDatasetMetric(data_orig,
                                      unprivileged_groups=unprivileged_groups,
                                      privileged_groups=privileged_groups)

print("Base rate (mean label) privileged:", metric_orig.mean_positive_rate(privileged=True))
print("Base rate unprivileged:", metric_orig.mean_positive_rate(privileged=False))
print("Disparate impact (unprivileged / privileged):", metric_orig.disparate_impact())

# ----- Cell 5: Train a simple baseline classifier (logistic regression) -----
# Convert BinaryLabelDataset to pandas for sklearn pipeline
X = pd.DataFrame(data_orig.features, columns=data_orig.feature_names)
y = data_orig.labels.ravel()

# train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)

clf = Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression(solver='liblinear'))])
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Accuracy (baseline LR):", accuracy_score(y_test, y_pred))

# ----- Cell 6: Create aif360 BinaryLabelDataset for predictions -----
# build datasets for test set
X_test_arr = X_test.values
# create a BinaryLabelDataset for test with true labels
from aif360.datasets import BinaryLabelDataset
test_bld = BinaryLabelDataset(df=pd.concat([X_test.reset_index(drop=True),
                                            pd.Series(y_test, name='label')], axis=1),
                              label_names=['label'],
                              protected_attribute_names=['race'])
# create predicted dataset (copy and replace labels)
pred_bld = test_bld.copy()
pred_bld.labels = y_pred.reshape(-1,1)

# ----- Cell 7: Classification metrics -----
class_metric = ClassificationMetric(test_bld, pred_bld,
                                    unprivileged_groups=unprivileged_groups,
                                    privileged_groups=privileged_groups)

print("False positive rate (privileged):", class_metric.false_positive_rate(privileged=True))
print("False positive rate (unprivileged):", class_metric.false_positive_rate(privileged=False))
print("False positive rate difference (unpriv - priv):", class_metric.false_positive_rate_difference())

print("False negative rate difference (unpriv - priv):", class_metric.false_negative_rate_difference())

# ----- Cell 8: Visualize disparities -----
labels = ['Disparate Impact', 'FPR diff', 'FNR diff']
values = [metric_orig.disparate_impact(),
          class_metric.false_positive_rate_difference(),
          class_metric.false_negative_rate_difference()]

plt.figure(figsize=(7,4))
plt.barh(labels, values)
plt.title('Key fairness metrics (positive is worse for unprivileged where applicable)')
plt.xlabel('Value')
plt.grid(axis='x', linestyle='--', alpha=0.4)
plt.show()

# ----- Cell 9: Simple remediation: Reweighing + retrain -----
rw = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
rw.fit(data_orig)
data_transf = rw.transform(data_orig)

# convert to pandas for sklearn
X_tr = pd.DataFrame(data_transf.features, columns=data_transf.feature_names)
y_tr = data_transf.labels.ravel()
sample_weights = data_transf.instance_weights

# train logistic with sample weights
clf_w = LogisticRegression(solver='liblinear')
clf_w.fit(X_tr, y_tr, sample_weight=sample_weights)
# evaluate on test set (same test split as before)
y_pred_w = clf_w.predict(X_test)
pred_bld_w = test_bld.copy()
pred_bld_w.labels = y_pred_w.reshape(-1,1)

class_metric_w = ClassificationMetric(test_bld, pred_bld_w,
                                      unprivileged_groups=unprivileged_groups,
                                      privileged_groups=privileged_groups)

print("After reweighing -> FPR diff:", class_metric_w.false_positive_rate_difference())
print("After reweighing -> Disparate impact (approx):", BinaryLabelDatasetMetric(data_orig,
                                        unprivileged_groups=unprivileged_groups,
                                        privileged_groups=privileged_groups).disparate_impact())
