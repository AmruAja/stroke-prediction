"""Shared manual cross-validation configuration for all experiment stages."""

# Set this to one integer from 2 through 10 before a run. Inner and outer CV
# use exactly the same K. Outputs are written to K-specific directories.
K_FOLDS = 10
N_REPEATS = 2
RANDOM_STATE = 42

if not 2 <= K_FOLDS <= 10:
    raise ValueError("K_FOLDS must be an integer from 2 through 10.")
