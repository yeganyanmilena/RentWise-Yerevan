"""RentWise Yerevan - algorithmic rental-market fair-price engine.

Layers
------
geo / ontology : knowledge-engineering layer (municipal real-estate ontology)
harvest        : listing parser + polite fetchers
storage        : SQLite listing store, price history, review queue
model          : geo-aware ML pipeline (Pandas + scikit-learn)
index          : neighbourhood price indexes
fraud          : predatory-pricing / rental-fraud detectors
valuation      : orchestrates everything for one coordinate / listing
jobs           : weekly automation (cron entry points)
"""

__version__ = "2.0.0"
