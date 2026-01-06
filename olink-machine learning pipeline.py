# ==============================
# 0. Imports
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# ==============================
# 1. Load data
# ==============================
olink_path = r"C:\Users\shada50\Documents\Diabitis\Olink\olink-primary files-inputs\omics.csv"
pheno_path = r"C:\Users\shada50\Documents\Diabitis\Olink\group-Olink.xlsx"

df = pd.read_csv(olink_path, sep=';')
pheno = pd.read_excel(pheno_path)

# clean SampleID
df['SampleID'] = df['SampleID'].astype(str).str.strip()
pheno['SampleID'] = pheno['SampleID'].astype(str).str.strip()

# keep biological samples only
df = df[df['Sample_Type'] == 'SAMPLE']

# ==============================
# 2. Long → Wide reshape
# ==============================
df_small = df[['SampleID', 'markers', 'NPX']]

X_wide = df_small.pivot_table(
    index='SampleID',
    columns='markers',
    values='NPX',
    aggfunc='mean'
)

# fill missing values
X_wide = X_wide.fillna(X_wide.mean())

# ==============================
# 3. Merge phenotype
# ==============================
data = X_wide.merge(
    pheno,
    left_index=True,
    right_on='SampleID',
    how='inner'
)

# ==============================
# 4. Define binary label: Control vs Disease
# control = 0, disease (t1d + nt1d) = 1
# ==============================
data['DiseaseStatus'] = data['Group'].apply(
    lambda x: 0 if 'control' in x.lower() else 1
)

X = data.drop(columns=['SampleID', 'Group', 'DiseaseStatus'])
y = data['DiseaseStatus']

# ==============================
# 5. PCA (exploratory)
# ==============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
pca_df['Group'] = data['Group'].values

plt.figure(figsize=(6,5))
for g in pca_df['Group'].unique():
    subset = pca_df[pca_df['Group'] == g]
    plt.scatter(subset['PC1'], subset['PC2'], label=g, alpha=0.7)

plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA colored by group')
plt.legend(bbox_to_anchor=(1.05,1), loc='upper left')
plt.tight_layout()
plt.show()

# ==============================
# 6. Train / Test split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 7. Logistic Regression (L2)
# ==============================
logreg = LogisticRegression(
    penalty='l2',
    C=1.0,
    max_iter=2000
)

logreg.fit(X_train_scaled, y_train)

y_pred = logreg.predict(X_test_scaled)
y_prob = logreg.predict_proba(X_test_scaled)[:, 1]

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))
print(classification_report(y_test, y_pred))

# feature importance
importance = pd.Series(
    logreg.coef_[0],
    index=X.columns
).sort_values(key=np.abs, ascending=False)

# ==============================
# 8. Volcano-style plot
# ==============================
volcano_df = pd.DataFrame({
    'Protein': importance.index,
    'Coefficient': importance.values,
    'AbsCoeff': importance.abs().values
})

plt.figure(figsize=(7,6))
plt.scatter(
    volcano_df['Coefficient'],
    volcano_df['AbsCoeff'],
    alpha=0.7
)
plt.axvline(0, linestyle='--')
plt.xlabel('Effect size (Coefficient)')
plt.ylabel('Importance (|Coefficient|)')
plt.title('Volcano-style plot: Disease vs Control')
plt.show()

# ==============================
# 9. Elastic Net Logistic Regression
# ==============================
enet = LogisticRegression(
    penalty='elasticnet',
    solver='saga',
    l1_ratio=0.5,
    C=0.5,
    max_iter=5000
)

enet.fit(X_train_scaled, y_train)

y_pred_enet = enet.predict(X_test_scaled)
y_prob_enet = enet.predict_proba(X_test_scaled)[:, 1]

print("Elastic Net")
print("Accuracy:", accuracy_score(y_test, y_pred_enet))
print("ROC AUC:", roc_auc_score(y_test, y_prob_enet))

enet_importance = pd.Series(
    enet.coef_[0],
    index=X.columns
)

selected_features = enet_importance[enet_importance != 0] \
    .sort_values(key=np.abs, ascending=False)

print("Selected features (Elastic Net):")
print(selected_features.head(20))
print("Number of selected proteins:", selected_features.shape[0])
