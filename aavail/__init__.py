"""AAVAIL monthly revenue forecasting service.

A production-shaped package for the IBM AI Enterprise Workflow capstone:

* :mod:`aavail.ingestion`      monthly invoice JSON -> gap-free daily series
* :mod:`aavail.features`       30-day-ahead feature engineering
* :mod:`aavail.model`          model comparison, training, saving, prediction
* :mod:`aavail.logging_utils`  JSON-lines audit logs (train / predict / monitor)
* :mod:`aavail.monitoring`     post-production forecast monitoring
* :mod:`aavail.api`            Flask API (/health, /train, /predict, /logfile)
"""

__version__ = "1.0.0"
