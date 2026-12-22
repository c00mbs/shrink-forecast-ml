"""Demo entry point: train on synthetic data, print held-out metrics."""
import sys
from .config import load_config
from .data import generate_dataset
from .boosting import GradientBoostingRegressor
from .conformal import SplitConformalRegressor, interval_coverage, mean_width
from .metrics import all_metrics, train_test_split_indices

def main(argv=None):
    cfg=load_config(argv[0] if argv else None)
    X,y,names=generate_dataset(n=cfg.n_rows,seed=cfg.seed)
    tr,te=train_test_split_indices(len(y),0.25,seed=cfg.seed)
    fit_idx,cal_idx=train_test_split_indices(len(tr),0.25,seed=cfg.seed+1)
    fit=[tr[i] for i in fit_idx]; cal=[tr[i] for i in cal_idx]
    model=GradientBoostingRegressor(n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,subsample=cfg.subsample,
        max_features=cfg.max_features,random_state=cfg.seed)
    conf=SplitConformalRegressor(model,alpha=cfg.alpha)
    conf.fit([X[i] for i in fit],[y[i] for i in fit],[X[i] for i in cal],[y[i] for i in cal])
    preds=conf.predict([X[i] for i in te]); yte=[y[i] for i in te]
    iv=conf.predict_interval([X[i] for i in te])
    m=all_metrics(yte,preds)
    print("SYNTHETIC data only — not real store measurements.")
    print(f"test n={len(te)} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} R2={m['r2']:.4f}")
    print(f"conformal {int((1-cfg.alpha)*100)}% intervals: coverage={interval_coverage(yte,iv):.4f} mean_width={mean_width(iv):.4f}")
    ranked=sorted(zip(names,model.feature_importances_),key=lambda t:-t[1])
    print("feature importance:",", ".join(f"{n}={v:.3f}" for n,v in ranked))
    return 0
if __name__=="__main__":
    sys.exit(main(sys.argv[1:]))
