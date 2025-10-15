#!/usr/bin/env python
# coding: utf-8

# In[56]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report,precision_score, recall_score, 
                            mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam




# In[57]:


get_ipython().system('mkdir -p data')
get_ipython().system('kaggle datasets download -d blastchar/telco-customer-churn -p data --unzip')


# In[58]:


data = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(data)

print("Dataset shape:", df.shape)
df.head()


# In[59]:


get_ipython().system('git add data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
get_ipython().system('git commit -m "Add Customer Churn dataset"')
get_ipython().system('git push origin main')


# ## EDA

# In[60]:


df.info()


# In[61]:


print("Checking Null vals\n", df.isnull().sum())


# In[62]:


print("Numeric Data Stats Summary")
display(df.describe())


# In[63]:


print("Categorical Data Stats Summary")
display(df.describe(include='object'))


# In[64]:


for col in df.columns:
    if col != 'customerID':
        print(f"\nColumn: {col}")
        print(df[col].unique())


# ## Data Encoding

# In[69]:


df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)

le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col].astype(str).str.strip())


# ## Train Test Split

# In[34]:


X = df.drop(columns=['Churn'])
y = df['Churn']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# Splitting Temp Data into Test and Val
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print("Train Shape :", X_train.shape, y_train.shape)
print("Val Shape   :", X_val.shape, y_val.shape)
print("Test Shape  :", X_test.shape, y_test.shape)


# ## Data Scaling

# In[35]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

os.makedirs("saved_models", exist_ok=True)
joblib.dump(scaler, "saved_models/scaler.pkl")


# ## Models Definition and Training

# In[73]:


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=200, learning_rate=0.05,
        use_label_encoder=False, eval_metric='logloss', random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=7)
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan

    results.append([name, acc, prec, rec, f1, auc, mse, mae])
    print(classification_report(y_test, y_pred, digits=3))

    model_path = f"saved_models/{name.replace(' ', '_').lower()}.pkl"
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(model, model_path)

print("\nTraining Neural Network...")

nn = Sequential([Dropout(0.3), Dense(32, activation='relu'), Dropout(0.3), Dense(16, activation='relu'), Dense(1, activation='sigmoid')])
nn.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
history = nn.fit(X_train_scaled, y_train, validation_data=(X_val_scaled, y_val), epochs=50, batch_size=32, verbose=1)

y_prob_nn = nn.predict(X_test_scaled).ravel()
y_pred_nn = (y_prob_nn > 0.5).astype(int)

acc_nn = accuracy_score(y_test, y_pred_nn)
prec_nn = precision_score(y_test, y_pred_nn, zero_division=0)
rec_nn = recall_score(y_test, y_pred_nn)
f1_nn = f1_score(y_test, y_pred_nn)
auc_nn = roc_auc_score(y_test, y_prob_nn)
mse_nn = mean_squared_error(y_test, y_prob_nn)
mae_nn = mean_absolute_error(y_test, y_prob_nn)

results.append(["Neural Network", acc_nn, prec_nn, rec_nn, f1_nn, auc_nn, mse_nn, mae_nn])
print("\nNeural Network:\n", classification_report(y_test, y_pred_nn, digits=3))

nn.save("saved_models/neural_network.keras")

# Results summary
results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "MSE", "MAE"])
results_df = results_df.sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)

print("\n Model Performance Summary:")
print(results_df)


# ## Results Plotting

# In[74]:


metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "MSE", "MAE"]

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("tab10")

n_cols = 3
n_rows = (len(metrics) + n_cols - 1) // n_cols
fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(18, 12))
axes = axes.flatten()

for i, metric in enumerate(metrics):
    ax = axes[i]
    
    sns.barplot(data=results_df,x="Model",y=metric,ax=ax,hue="Model",dodge=False,edgecolor="black",linewidth=0.7)

    for container in ax.containers:
        ax.bar_label(container, labels=[f"{bar.get_height():.3f}" for bar in container], label_type="edge", fontsize=9, color="black")
        for bar in container:
            ax.plot(bar.get_x() + bar.get_width() / 2,bar.get_height(),"ko", markersize=4)

    ax.set_title(metric, fontsize=13, weight="bold", pad=10)
    ax.set_xlabel("")
    ax.set_ylabel(metric, fontsize=11)
    ax.tick_params(axis="x", rotation=35)

    if ax.get_legend():
        ax.get_legend().remove()

for j in range(len(metrics), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout(pad=2.5)
plt.show()



# In[80]:


from pathlib import Path
import mlflow

proj_dir = Path(r"C:\Users\Muhammad Nauman\Desktop\customer_churn")
save_dir = proj_dir / "saved_models"
mlrun_dir = proj_dir / "mlruns"

# Load scaler
scaler = joblib.load(save_dir / "scaler.pkl")

# setting up MLflow
mlflow.set_tracking_uri(mlrun_dir.as_uri())
mlflow.set_experiment("Customer Churn Evaluation")

for file in [f for f in os.listdir(save_dir) if f.endswith((".pkl", ".keras")) and "scaler" not in f.lower()]:
    model_name = file.replace("_", " ").replace(".pkl", "").replace(".keras", "").title()
    model_path = save_dir / file


    if file.endswith(".pkl"):
        model = joblib.load(model_path)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    else:
        model = tf.keras.models.load_model(model_path)
        y_prob = model.predict(X_test_scaled).ravel()
        y_pred = (y_prob > 0.5).astype(int)

    y_pred = np.round(y_pred).astype(int)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else float("nan")
    mse = mean_squared_error(y_test, y_prob if y_prob is not None else y_pred)
    mae = mean_absolute_error(y_test, y_prob if y_prob is not None else y_pred)
    r2 = r2_score(y_test, y_prob if y_prob is not None else y_pred)

# Log metrics and artifacts to MLflow
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params({
            "model_type": "Keras" if file.endswith(".keras") else "Sklearn"
        })
        mlflow.log_metrics({
            "accuracy": acc,
            "f1_score": f1,
            "roc_auc": auc,
            "mse": mse,
            "mae": mae,
            "r2": r2
        })
        mlflow.log_artifact(str(model_path))

        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.figure(figsize=(5, 4))
            plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})", color="blue")
            plt.plot([0, 1], [0, 1], "k--")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve - {model_name}")
            plt.legend()
            roc_path = save_dir / f"roc_{model_name.replace(' ', '_')}.png"
            plt.savefig(roc_path)
            plt.close()
            mlflow.log_artifact(str(roc_path))

print(f"\nMLflow tracking directory: {mlrun_dir}")
mlflow_uri = "file:///" + str(mlrun_dir).replace("\\", "/")
print(f"Run MLflow UI with:\nmlflow ui --backend-store-uri {mlflow_uri}")


# In[40]:


import threading, os

def run_mlflow_ui():
    os.system("mlflow ui --port 5000 --backend-store-uri file:///C:/Users/Muhammad%20Nauman/Desktop/customer_churn/mlruns")

thread = threading.Thread(target=run_mlflow_ui)
thread.start()

print("MLflow UI is running at: http://127.0.0.1:5000")


# In[ ]:





# In[82]:


get_ipython().system('jupyter nbconvert --to script "C:\\Users\\Muhammad Nauman\\customer_churn.ipynb" --output-dir="C:\\Users\\Muhammad Nauman\\Desktop\\customer_churn\\source"')


# In[ ]:




