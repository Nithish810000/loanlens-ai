"""Synthetic lead model training, persistence, prediction, and explanations."""
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

FINANCIAL=["salary_stability","savings_ratio","emi_burden","want_spend_ratio","balance_volatility","low_balance_days","income_regularity","spending_discipline"]
INTENT=["eligibility_checks","return_visits","dwell_minutes","kyc_started","documents_uploaded","offer_views","application_completed"]
FEATURES=FINANCIAL+INTENT
LABELS=["Hot Lead","Warm Lead","Cold Lead","Window Shopper"]

def synthetic_customers(n=4000,seed=42):
 r=np.random.default_rng(seed); d=pd.DataFrame({"salary_stability":r.beta(5,2,n),"savings_ratio":r.beta(2.3,5,n),"emi_burden":r.beta(2,6,n),"want_spend_ratio":r.beta(2.5,4,n),"balance_volatility":r.beta(2,5,n),"low_balance_days":r.gamma(1.6,2,n),"income_regularity":r.beta(5,2,n),"spending_discipline":r.beta(4,2.5,n),"eligibility_checks":r.poisson(1.7,n),"return_visits":r.poisson(2.2,n),"dwell_minutes":r.gamma(2.5,4,n),"kyc_started":r.binomial(1,.57,n),"documents_uploaded":r.binomial(1,.42,n),"offer_views":r.poisson(2,n),"application_completed":r.binomial(1,.28,n)})
 finance=.18*d.salary_stability+.16*d.savings_ratio+.14*(1-d.emi_burden)+.12*(1-d.want_spend_ratio)+.1*(1-d.balance_volatility)+.08*np.clip(1-d.low_balance_days/8,0,1)+.1*d.income_regularity+.12*d.spending_discipline
 intent=.12*np.clip(d.return_visits/5,0,1)+.1*np.clip(d.dwell_minutes/25,0,1)+.18*d.kyc_started+.24*d.documents_uploaded+.12*np.clip(d.offer_views/5,0,1)+.24*d.application_completed
 score=.62*finance+.38*intent+r.normal(0,.035,n); d["lead_tier"]=pd.cut(score,[-1,.42,.58,.72,2],labels=["Window Shopper","Cold Lead","Warm Lead","Hot Lead"]).astype(str); return d

def train_model(output="artifacts/lead_model.joblib",seed=42):
 d=synthetic_customers(seed=seed); X=d[FEATURES]; y=d.lead_tier; Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=seed,stratify=y)
 model=RandomForestClassifier(n_estimators=350,max_depth=10,min_samples_leaf=5,class_weight="balanced",random_state=seed).fit(Xtr,ytr)
 report=classification_report(yte,model.predict(Xte),output_dict=True,zero_division=0); importance=permutation_importance(model,Xte,yte,n_repeats=3,random_state=seed).importances_mean
 bundle={"model":model,"features":FEATURES,"metrics":report,"global_importance":dict(zip(FEATURES,importance))}; Path(output).parent.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,output);return bundle

def load_or_train(path="artifacts/lead_model.joblib"): return joblib.load(path) if Path(path).exists() else train_model(path)

def predict(bundle, features: dict):
 X=pd.DataFrame([{f:features.get(f,0) for f in bundle["features"]}]); model=bundle["model"]; probs=dict(zip(model.classes_,model.predict_proba(X)[0])); label=max(probs,key=probs.get)
 # Local, model-agnostic contribution: probability change from neutral baseline.
 base=X.copy(); neutral={f:.5 for f in FINANCIAL};neutral.update({"eligibility_checks":1,"return_visits":1,"dwell_minutes":5,"kyc_started":0,"documents_uploaded":0,"offer_views":1,"application_completed":0});base.loc[0]=[neutral[f] for f in bundle["features"]]
 cls=list(model.classes_).index(label); base_p=model.predict_proba(base)[0,cls]; contrib={}
 for f in bundle["features"]:
  z=base.copy();z.loc[0,f]=X.loc[0,f];contrib[f]=float(model.predict_proba(z)[0,cls]-base_p)
 return {"label":label,"probabilities":probs,"confidence":probs[label],"contributions":dict(sorted(contrib.items(),key=lambda x:abs(x[1]),reverse=True))}

