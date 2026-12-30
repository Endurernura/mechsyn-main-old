import os, random, torch
import numpy as np
from datetime import datetime
from pathlib import Path

def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_logger(log_dir=None, name='mechsyn', tensorboard=True):
    """Create a simple logger with TensorBoard and console output.

    Args:
        log_dir: Directory for TensorBoard logs. If None, auto-creates with timestamp.
        name: Experiment name prefix.

    Returns:
        Logger object with info(), log_scalar(), close() methods.
    """
    if log_dir is None:
        log_dir = Path(__file__).parent.parent.parent / 'outputs' / 'logs'

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = Path(log_dir) / f'{name}_{timestamp}'
    log_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(log_dir))

    class Logger:
        def __init__(self, writer, log_dir):
            self.writer = writer
            self.log_dir = log_dir
            self.step = 0

        def info(self, msg):
            print(f"[MechSyn] {msg}")

        def log_scalar(self, tag, value, step=None):
            if step is None:
                step = self.step
            else:
                self.step = max(self.step, step)
            if self.writer is not None:
                self.writer.add_scalar(tag, value, step)

        def log_scalars(self, tag_dict, step=None):
            if step is None:
                step = self.step
            else:
                self.step = max(self.step, step)
            if self.writer is not None:
                for tag, value in tag_dict.items():
                    self.writer.add_scalar(tag, value, step)

        def close(self):
            if self.writer is not None:
                self.writer.close()

        def global_step(self):
            self.step += 1
            return self.step

    return Logger(writer, log_dir)
