"""quantsched: quantity schedules and how buyers respond (v2).

Layers (see the v2 plan doc, Pipeline section):
  1 raw files (data/raw, never edited)
  2 verified lines (data/lines/<market>.parquet), with a cleaning waterfall
  3+ entities, schedules, order cycles, evidence, model, economics.
"""
