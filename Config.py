"""
NESTOR v3.1 - configuration (every setting of the final model in one place; no argparse, no sys.argv).

NESTOR = Nested Exceedance Stage-Threshold Operator for Riverine flood prediction.
Study area : Djadombe basin, Bertoua (East Cameroon), 30 km x 30 km, 30 m grid, daily 1985-2026.
Dataset    : DjadoFlood-30m (DjadoFlood-30m.zip in this repository), real data only.
Values are identical to those of the original single-file script nestor_bertoua.py (v3.1).
"""
import os

import numpy as np
import torch


class Config:
    # ---- paths
    DATA_ROOT = None                                   # None -> searched automatically (folder holding jeux_entrainement/ and sorties/)
    DATASET_ZIP = "DjadoFlood-30m.zip"                 # extracted automatically into OUT_DIR/dataset when the folder is not found
    SEARCH_ROOTS = ["/kaggle/input", "/kaggle/working", "."]
    OUT_DIR = "/kaggle/working/nestor_outputs" if os.path.isdir("/kaggle/working") else "./nestor_outputs"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_THREADS = 4

    # ---- splits
    SPINUP_END = "1985-12-31"          # first year = warm-up of the reservoirs (excluded from every loss / metric)
    TRAIN_END = "2012-12-31"
    VAL_END = "2018-12-31"             # test = 2019-01-01 ... end of series
    BLOCK_PX = 100                      # 3 km spatial blocks
    N_FOLDS = 5
    HOLDOUT_FOLD = 0                    # zone B (never seen in training or validation)
    SPLIT_SEED = 42
    PROF_MIN = 0.15                     # m, HAND-FIM flooded criterion

    # ---- inputs
    CLIM_FEATS = ["P", "P_era5", "ETP", "T2M", "DTR", "RH2M", "GWETTOP", "GWETROOT", "GWETPROF", "doy_sin", "doy_cos"]
    HORIZONS = [0, 1, 2, 3]

    # ---- NESTOR architecture
    C1, K1, TAU1 = 16, 12, (1.0, 2000.0)     # driver channels, reservoirs per channel, time-constant range (days)
    C2, K2, TAU2 = 16, 8, (0.5, 500.0)       # effective-inflow channels, routing reservoirs, range
    PROD_HIDDEN = 48
    HEAD_HIDDEN = 64
    DROPOUT = 0.1
    THETA_HIDDEN = 64                         # capacity of the reach hypernetwork (RC-MOC)
    THETA_DROPOUT = 0.12                      # gentle regularization across zone-A training reaches
    THETA_LR = 2.5e-3                         # learning rate of the reach hypernetwork (the temporal encoder uses LR)
    THETA_WEIGHT_DECAY = 1e-3                 # 10x stronger L2 on the reach hypernetwork
    REACH_NOISE_STD = 0.02                    # Gaussian jitter on the standardized reach descriptors during training
    N_KNOTS = 8
    TAU_MIN = 0.02                            # sharp physical stage-threshold transition
    REACH_HEIGHTS = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]   # m above drainage (hypsometric curve)
    CONVEYANCE_GRID = list(np.geomspace(0.05, 10.0, 16))             # 16-point conveyance (logK) + volume (logV) spectrum

    # ---- training (fixed budget; the final EMA weights are the ones evaluated and saved as best.pt)
    STEPS = 4000
    LR = 3e-3
    WEIGHT_DECAY = 1e-4
    WARMUP = 150
    GRAD_CLIP = 1.0
    EMA_DECAY = 0.995                          # exponential moving average of model weights for validation and test evaluation
    B_PIX = 1024                               # pixels per step
    T_DATES = 48                               # dates per step  -> 49 152 pixel-date pairs per step
    Q_DAY_FRAC = 0.5                           # fraction of training days used in each discharge loss
    PIX_STRATA = {"uniform": 0.30, "hand5": 0.35, "hand2": 0.35}   # covariate strata (HAND <= 5 m, <= 2 m)
    DATE_WET_FRAC = 0.5                        # half of the dates drawn among wet days (GR4J discharge >= Q80)
    WET_QUANTILE = 0.80
    LAMBDA_Q = 1.0                             # weight of the discharge loss
    LAMBDA_F = 1.0                             # weight of the flood (exceedance) loss
    BETA_PEAK = 0.25                           # weight of the linear-scale (peak-sensitive) discharge error
    EVAL_EVERY = 100
    CKPT_EVERY = 250                           # last.pt every N steps; an interrupted run resumes automatically
    VAL_PIX = 6000                             # temporal validation: zone-A pixels on 2013-2018 days
    VAL_DATE_STRIDE = 3

    SEEDS = [42, 43, 44]

    # ---- inference / evaluation (strictly on the held-out test period and on zone B)
    TEST_DATE_STRIDE = 5
    EVAL_PIX_PER_SET = 40000                    # per evaluation set (zone A/B x uniform/HAND<=5 m)
    EVAL_PIX_CHUNK = 2048
    GRID_STRIDE = 3                             # 90 m grid for area series and annual maps
    N_PERM_REPEATS = 3
    IG_DAYS = 730                               # look-back of the attribution maps (days)
    SUSC_YEARS = (1986, 2025)                   # years that define the susceptibility label (flooded >= 10 % of years)

    # ---- complexity profiling (pure inference, no data loading)
    PROFILE_REPEATS = 7
    PROFILE_WARMUP = 2
    PROFILE_THREADS = 4


cfg = Config()
