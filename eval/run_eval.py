"""Evaluation harness. Deterministic: fixed seeds everywhere.
Protocol: 1600 synthetic rows -> 25% held-out test. Remaining 75% split into
fit (75%) / conformal calibration (25%). 5-fold CV on the non-test portion.
Baselines: train-mean and ridge regression, fitted on the same fit split.
Bootstrap CIs are paired percentile intervals on the test set.
"""
import pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from shrink_forecast_ml.data import generate_dataset
from shrink_forecast_ml.boosting import GradientBoostingRegressor
from shrink_forecast_ml.linear import RidgeRegression
from shrink_forecast_ml.conformal import SplitConformalRegressor, interval_coverage, mean_width
from shrink_forecast_ml.drift import psi_report
from shrink_forecast_ml.metrics import (all_metrics, kfold_indices,
    train_test_split_indices, bootstrap_mae_ci, bootstrap_mae_diff_ci)

def make_model(seed=42):
    return GradientBoostingRegressor(n_estimators=250,learning_rate=0.05,max_depth=3,
        min_samples_leaf=10,subsample=0.8,max_features=0.85,random_state=seed)

def main():
    X,y,names=generate_dataset(n=1600,seed=42)
    print("dataset: SYNTHETIC (fictional), n=1600, seed=42, target=shrink % of sales")
    tr,te=train_test_split_indices(len(y),0.25,seed=42)
    # 5-fold CV on non-test portion
    cv=[]
    for f_tr,f_va in kfold_indices(len(tr),k=5,seed=123):
        a=[tr[i] for i in f_tr]; b=[tr[i] for i in f_va]
        m=make_model().fit([X[i] for i in a],[y[i] for i in a])
        cv.append(all_metrics([y[i] for i in b],m.predict([X[i] for i in b])))
    for key in ("mae","rmse","r2"):
        vals=[c[key] for c in cv]
        print(f"cv5 {key}: mean={sum(vals)/len(vals):.4f} folds={[round(v,4) for v in vals]}")
    fit_rel,cal_rel=train_test_split_indices(len(tr),0.25,seed=43)
    fit=[tr[i] for i in fit_rel]; cal=[tr[i] for i in cal_rel]
    Xfit=[X[i] for i in fit]; yfit=[y[i] for i in fit]
    Xcal=[X[i] for i in cal]; ycal=[y[i] for i in cal]
    Xte=[X[i] for i in te]; yte=[y[i] for i in te]
    conf=SplitConformalRegressor(make_model(),alpha=0.10).fit(Xfit,yfit,Xcal,ycal)
    preds=conf.predict(Xte); iv=conf.predict_interval(Xte)
    ridge=RidgeRegression(alpha=1.0).fit(Xfit,yfit); rp=ridge.predict(Xte)
    mean_pred=[sum(yfit)/len(yfit)]*len(yte)
    for label,p in (("gbt",preds),("ridge",rp),("mean",mean_pred)):
        m=all_metrics(yte,p)
        print(f"test {label}: MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} R2={m['r2']:.4f}")
    lo,hi=bootstrap_mae_ci(yte,preds)
    print(f"gbt MAE bootstrap 95% CI: [{lo:.4f}, {hi:.4f}]")
    lo,hi=bootstrap_mae_diff_ci(yte,preds,rp)
    print(f"MAE(gbt)-MAE(ridge) paired bootstrap 95% CI: [{lo:.4f}, {hi:.4f}]")
    print(f"conformal alpha=0.10 half_width={conf.half_width_:.4f} "
          f"coverage={interval_coverage(yte,iv):.4f} mean_width={mean_width(iv):.4f} n_cal={conf.n_cal_}")
    ranked=sorted(zip(names,conf.model.feature_importances_),key=lambda t:-t[1])
    print("feature importance (split gain): "+", ".join(f"{n}={v:.4f}" for n,v in ranked))
    rep=psi_report(Xfit,Xte,names)
    print("PSI fit->test: "+", ".join(f"{n}={rep[n]['psi']:.4f}" for n in names))
    shifted=[row[:] for row in Xte]
    for row in shifted: row[6]=min(0.95,row[6]+0.25)  # self-checkout share jumps
    rep2=psi_report(Xfit,shifted,names)
    print(f"PSI under simulated self-checkout shift: self_checkout_share={rep2['self_checkout_share']['psi']:.4f} ({rep2['self_checkout_share']['verdict']})")
    print(f"train loss first={conf.model.train_loss_[0]:.4f} last={conf.model.train_loss_[-1]:.4f}")
if __name__=="__main__": main()
