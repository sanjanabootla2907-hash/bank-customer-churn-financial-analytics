import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
import joblib

def add_features(df):
    x=df.copy()
    x["BalanceSalaryRatio"]=x["Balance"]/(x["EstimatedSalary"].replace(0,np.nan))
    x["ProductDensity"]=x["NumOfProducts"]/(x["Tenure"]+1)
    x["EngagementProduct"]=x["IsActiveMember"]*x["NumOfProducts"]
    x["AgeTenure"]=x["Age"]*x["Tenure"]
    return x.replace([np.inf,-np.inf],np.nan)

def main(path, outdir):
    os.makedirs(outdir,exist_ok=True)
    df=pd.read_csv(path)
    required=["CreditScore","Geography","Gender","Age","Tenure","Balance","NumOfProducts",
              "HasCrCard","IsActiveMember","EstimatedSalary","Exited"]
    missing=set(required)-set(df.columns)
    if missing: raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    df=add_features(df)
    y=df["Exited"].astype(int)
    X=df.drop(columns=["Exited","CustomerId","Surname"],errors="ignore")
    cats=X.select_dtypes(include=["object","category"]).columns.tolist()
    nums=[c for c in X.columns if c not in cats]
    pre=ColumnTransformer([
        ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums),
        ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                         ("onehot",OneHotEncoder(handle_unknown="ignore"))]),cats)
    ])
    models={
      "LogisticRegression":LogisticRegression(max_iter=1500,class_weight="balanced"),
      "DecisionTree":DecisionTreeClassifier(max_depth=6,min_samples_leaf=15,class_weight="balanced",random_state=42),
      "RandomForest":RandomForestClassifier(n_estimators=350,min_samples_leaf=5,class_weight="balanced",random_state=42),
      "GradientBoosting":GradientBoostingClassifier(random_state=42)
    }
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    rows=[]; fitted={}
    for name,model in models.items():
        pipe=Pipeline([("prep",pre),("model",model)])
        pipe.fit(Xtr,ytr)
        p=pipe.predict_proba(Xte)[:,1]
        pred=(p>=.5).astype(int)
        rows.append({"Model":name,"Accuracy":accuracy_score(yte,pred),
                     "Precision":precision_score(yte,pred,zero_division=0),
                     "Recall":recall_score(yte,pred,zero_division=0),
                     "F1":f1_score(yte,pred,zero_division=0),
                     "ROC_AUC":roc_auc_score(yte,p)})
        fitted[name]=pipe
    metrics=pd.DataFrame(rows).sort_values("ROC_AUC",ascending=False)
    metrics.to_csv(os.path.join(outdir,"model_metrics.csv"),index=False)
    best_name=metrics.iloc[0]["Model"]
    best=fitted[best_name]
    joblib.dump(best,os.path.join(outdir,"best_churn_model.joblib"))
    with open(os.path.join(outdir,"model_info.json"),"w") as f:
        json.dump({"best_model":best_name,"threshold":0.5,"features":list(X.columns)},f,indent=2)
    # Save holdout predictions for distribution and audit
    pd.DataFrame({"actual":yte.to_numpy(),"probability":best.predict_proba(Xte)[:,1]}).to_csv(
        os.path.join(outdir,"holdout_predictions.csv"),index=False)
    print(metrics.to_string(index=False))
    print(f"\nSaved best model: {best_name} in {outdir}")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/sample_bank_churn_synthetic.csv")
    ap.add_argument("--outdir",default="models")
    a=ap.parse_args()
    main(a.data,a.outdir)
