# Real data — provenance, licence, and what it is not

`uci_online_retail_daily.csv` is a daily aggregation (305 trading
days, 2010-12-01 to 2011-12-09) of the **Online Retail** dataset:

> Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning
> Repository. https://doi.org/10.24432/C5BW33
> Source: https://archive.ics.uci.edu/dataset/352/online+retail

Licensed under the Creative Commons Attribution 4.0 International
licence (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/
This file is the attribution. The aggregation is ours (rules in
`src/shrink_forecast_ml/realdata.py`, regeneration in
`eval/build_real_sample.py`); the underlying transactions are the
dataset author's. Neither the author nor UCI endorses this project.
Customer identifiers from the source are not included — only daily
counts and value totals.

**What it is not:** this is not shrink data, and no result computed
from it describes shrink in any store. It is real cancellation/returns
loss data from one UK online retailer, used as the closest
licence-clean public analogue for validating temporal forecasting
methodology. The forecasting target is named accordingly
(`next7_cancel_share_pct`) everywhere it appears.
