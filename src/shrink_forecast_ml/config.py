"""Config loading with strict validation: unknown keys and out-of-range
values are errors, not silently ignored."""
from __future__ import annotations
import json
from dataclasses import dataclass, fields

@dataclass
class Config:
    n_estimators:int=250; learning_rate:float=0.05; max_depth:int=3
    min_samples_leaf:int=10; subsample:float=0.8; max_features:float=0.85
    alpha:float=0.10; seed:int=42; n_rows:int=1600

_RANGES={"n_estimators":(1,5000),"learning_rate":(0.001,1.0),"max_depth":(1,12),
         "min_samples_leaf":(1,500),"subsample":(0.05,1.0),"max_features":(0.05,1.0),
         "alpha":(0.01,0.5),"n_rows":(100,100000)}

def validate_config(raw):
    if not isinstance(raw,dict): raise ValueError("config must be a JSON object")
    known={f.name for f in fields(Config)}
    unknown=set(raw)-known
    if unknown: raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg=Config(**raw)
    for key,(lo,hi) in _RANGES.items():
        v=getattr(cfg,key)
        if isinstance(v,bool) or not isinstance(v,(int,float)):
            raise ValueError(f"{key} must be numeric")
        if not lo<=v<=hi: raise ValueError(f"{key}={v} outside [{lo},{hi}]")
    if isinstance(cfg.seed,bool) or not isinstance(cfg.seed,int):
        raise ValueError("seed must be an integer")
    return cfg

def load_config(path=None):
    if path is None: return Config()
    with open(path,encoding="utf-8") as fh: return validate_config(json.load(fh))
