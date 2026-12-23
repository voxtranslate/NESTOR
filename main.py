"""
NESTOR v3.1 - main: full training (3 seeds) followed by the full test-only inference and evaluation.
No smoke test, no ablation: the final model is trained for its fixed budget (Config.STEPS) and every output used in
the article (tables, figures, maps) is produced by the Inferencer.

Run (Kaggle, GPU optional):
    1. add DjadoFlood-30m.zip (or its extracted folder) and these .py files to the notebook,
    2. python main.py     (or:  from main import main; main())
Training resumes automatically from the last checkpoint (written every Config.CKPT_EVERY steps) if a session is interrupted.
"""
import os
import time

import torch

from Config import cfg
from Datasets import DjadoFloodDataset
from Inferencer import Inferencer
from Trainer import Trainer


def main(c=cfg):
    torch.set_num_threads(c.NUM_THREADS)
    os.makedirs(c.OUT_DIR, exist_ok=True)
    t0 = time.time()
    data = DjadoFloodDataset(c)
    trained, run_dirs = {}, {}
    for s in c.SEEDS:
        tr = Trainer(c, data, s)
        trained[s] = tr.train(); run_dirs[s] = tr.dir
    Inferencer(c, data).run(trained, run_dirs)
    print("finished in", round((time.time() - t0) / 60, 1), "min ->", c.OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
