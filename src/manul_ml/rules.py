"""Fixed rules shared by the risk model and the plan engine.

Every number that encodes a domain rule lives here with its source, so a
question such as "why 0.9 for a goat?" has one place to look.
"""

# Sheep units per head: how an animal's grazing compares with a sheep's. These
# are the National Statistics Office weights (Purevjav et al. 2025, supplement
# Table S3). So 10 cattle count as 60 sheep units.
SHEEP_UNITS = {"sheep": 1.0, "goat": 0.9, "cattle": 6.0, "horse": 7.0, "camel": 5.0}

# The five species in a fixed order, for naming and looping over herd columns.
SPECIES = tuple(SHEEP_UNITS)
