import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .metrics import compute_all_metrics


# ==========================================
def soft_clip_loss(z_drug, z_cell, targets, temperature=0.07, sigma=1.0):
    """Align both directions with a response-similarity distribution."""
    distances = (targets - targets.T).square()
    affinity = torch.exp(-distances / (2 * sigma**2))
    probabilities = affinity / (affinity.sum(1, keepdim=True) + 1e-8)
    scores = (F.normalize(z_drug, dim=-1) @ F.normalize(z_cell, dim=-1).T) * (1 / temperature)
    return sum(F.kl_div(x.log_softmax(-1), probabilities, reduction="batchmean")
               for x in (scores, scores.T)) * 0.5


def prediction_loss(y_pred, y_true, task_type="regression"):
    if task_type != "regression":
        raise ValueError("Expected a continuous response")
    return F.mse_loss(y_pred, y_true)


def slot_diversity_loss(path_attention, path_mask):
    """Encourage different evidence slots to attend to different paths.

    L_div = mean(cosine_similarity(slot_attention_k, slot_attention_l))
            for k != l, averaged over batch

    Args:
        path_attention: [B, K, M, P] per-expert path attention weights
        path_mask: [B, P] valid path mask

    Returns:
        scalar loss
    """
    B, K, M, P = path_attention.shape

    if K <= 1:
        return torch.tensor(0.0, device=path_attention.device)

    # Aggregate over experts to get per-slot path distribution: [B, K, P]
    slot_path_dist = path_attention.sum(dim=2)  # [B, K, P]

    # Normalize each slot's attention over paths
    slot_path_norm = F.normalize(slot_path_dist + 1e-8, p=2, dim=-1)

    # Pairwise cosine similarity between slots
    total_sim = 0.0
    count = 0
    for k in range(K):
        for l in range(k + 1, K):
            sim = (slot_path_norm[:, k, :] * slot_path_norm[:, l, :]).sum(dim=-1)
            total_sim = total_sim + sim.mean()
            count += 1

    if count == 0:
        return torch.tensor(0.0, device=path_attention.device)

    return total_sim / count


# ==========================================
# 4. Expert balance loss
# ==========================================
def expert_balance_loss(router_probs, expert_available=None):
    """Penalize expert collapse (one expert dominating).

    Only used when expert collapse is detected.
    Encourages uniform usage over available experts.

    Args:
        router_probs: [B, K, M] expert routing probabilities
        expert_available: Optional [B, M] boolean mask

    Returns:
        scalar loss
    """
    B, K, M = router_probs.shape
    if M <= 1:
        return torch.tensor(0.0, device=router_probs.device)

    # Mean router probability per expert across batch and slots
    mean_probs = router_probs.mean(dim=[0, 1])  # [M]

    if expert_available is not None:
        avail = expert_available.float().mean(dim=0)  # [M]
        # Only penalize if expert is available but unused
        target = avail / (avail.sum() + 1e-8)
    else:
        target = torch.ones(M, device=router_probs.device) / M

    # KL divergence from uniform (or availability-weighted target)
    loss = (target * (target / (mean_probs + 1e-8)).log()).sum()
    return loss


# ==========================================
# 5. Combined Loss
# ==========================================
class CombinedLoss:
    """Full combined loss for MechSyn.

    L_total = L_pred + lambda_base * L_base + lambda_clip * L_clip
              + lambda_div * L_div (+ lambda_balance * L_balance)
    """

    def __init__(self, task_type='regression', lambda_base=0.3, lambda_clip=0.2,
                 lambda_div=0.01, lambda_balance=0.0,
                 clip_temperature=0.07, clip_sigma=1.0):
        self.task_type = task_type
        self.lambda_base = lambda_base
        self.lambda_clip = lambda_clip
        self.lambda_div = lambda_div
        self.lambda_balance = lambda_balance
        self.clip_temperature = clip_temperature
        self.clip_sigma = clip_sigma

    def compute(self, pred_output, targets, expert_available=None):
        """Compute total combined loss.

        Args:
            pred_output: PredictionOutput from model forward
            targets: [B, 1] ground truth
            expert_available: Optional [B, M] boolean

        Returns:
            total_loss: scalar
            loss_dict: dict of individual loss components
        """
        losses = {}

        # Main prediction loss
        losses['L_pred'] = prediction_loss(pred_output.y_hat, targets, self.task_type)

        # Base prediction auxiliary loss
        losses['L_base'] = prediction_loss(pred_output.y_base, targets, self.task_type)

        # Soft-CLIP cross-modal alignment loss
        losses['L_clip'] = soft_clip_loss(
            pred_output.z_pair, pred_output.z_cell, targets,
            temperature=self.clip_temperature, sigma=self.clip_sigma,
        )

        # Evidence slot diversity loss
        if pred_output.path_attention is not None and pred_output.candidate_paths is not None:
            losses['L_div'] = slot_diversity_loss(
                pred_output.path_attention, pred_output.candidate_paths.path_mask,
            )
        else:
            losses['L_div'] = torch.tensor(0.0, device=targets.device)

        # Expert balance loss (optional)
        if self.lambda_balance > 0 and pred_output.router_probs is not None:
            losses['L_balance'] = expert_balance_loss(
                pred_output.router_probs, expert_available,
            )
        else:
            losses['L_balance'] = torch.tensor(0.0, device=targets.device)

        # Total loss
        total = (
            losses['L_pred']
            + self.lambda_base * losses['L_base']
            + self.lambda_clip * losses['L_clip']
            + self.lambda_div * losses['L_div']
            + self.lambda_balance * losses['L_balance']
        )

        return total, losses


# ==========================================
# 6. Callbacks
# ==========================================
class EarlyStopping:
    """Early stopping with patience."""

    def __init__(self, patience=20, monitor='val_rmse', mode='min'):
        self.patience = patience
        self.monitor = monitor
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False

    def check(self, score, epoch):
        """Check if training should stop.

        Returns:
            is_best: bool, whether this is the best score so far
        """
        is_better = (
            score < self.best_score if self.mode == 'min'
            else score > self.best_score
        )
        if is_better:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False


class ModelCheckpoint:
    """Save model checkpoints."""

    def __init__(self, save_dir, monitor='val_rmse', mode='min'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else float('-inf')

    def save(self, model, optimizer, scheduler, epoch, metrics, filename):
        value = float(metrics[self.monitor])
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite validation {self.monitor}")
        if value >= self.best_score:
            return False
        self.best_score = value
        dest = self.save_dir / "best.ckpt"
        temp = dest.with_suffix(".tmp")
        torch.save({
            "epoch": int(epoch), "metrics": {name: float(value) for name, value in metrics.items()},
            "model_state_dict": model.state_dict(),
        }, temp)
        temp.replace(dest)
        return True


class MechSynTrainer:
    """MechSyn pretraining and joint optimization.

    Pretraining: CMIB pretraining (L_base + Soft-CLIP)
    Joint training: Joint finetuning (small CMIB LR)
    """

    def __init__(self, model, config, device='cuda', logger=None):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.logger = logger

        self.task_type = config['task']['type']
        self.checkpoint_dir = Path(config['output']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Loss function
        loss_cfg = config['loss']
        self.loss_fn = CombinedLoss(
            task_type=self.task_type,
            lambda_base=loss_cfg['lambda_base'],
            lambda_clip=loss_cfg['lambda_clip'],
            lambda_div=loss_cfg['lambda_div'],
            lambda_balance=loss_cfg['lambda_balance'],
            clip_temperature=loss_cfg['clip_temperature'],
            clip_sigma=loss_cfg['clip_sigma'],
        )

        # AMP scaler (FP16 mixed precision)
        self.use_amp = device.startswith('cuda')
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

    def _build_optimizer(self, params, lr, weight_decay=1e-4):
        return AdamW(params, lr=lr, weight_decay=weight_decay)

    def _build_scheduler(self, optimizer, epochs, warmup_epochs=5):
        warmup_epochs = min(warmup_epochs, epochs - 1) if epochs > 1 else 0
        if warmup_epochs > 0:
            warmup = LinearLR(
                optimizer, start_factor=0.1, total_iters=warmup_epochs,
            )
            cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
            return SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[warmup_epochs],
            )
        else:
            return CosineAnnealingLR(optimizer, T_max=epochs)

    def _train_epoch(self, loader, optimizer, scheduler=None):
        """Single training epoch with AMP (FP16 mixed precision)."""
        self.model.train()
        total_loss = 0.0
        n_batches = len(loader)

        grad_cfg = self.config['training'].get(
            'pretrain', self.config['training']
        )
        grad_clip = grad_cfg.get('grad_clip', 1.0)

        for batch in loader:
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            optimizer.zero_grad()

            # Forward with AMP autocast
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    pred_output = self.model(batch)
                    loss, loss_dict = self.loss_fn.compute(
                        pred_output, batch['target'],
                    )
                # Backward with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                pred_output = self.model(batch)
                loss, loss_dict = self.loss_fn.compute(
                    pred_output, batch['target'],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()

        if scheduler:
            scheduler.step()

        return total_loss / n_batches

    @torch.no_grad()
    def _validate_epoch(self, loader):
        """Single validation epoch. Returns metrics dict."""
        self.model.eval()
        all_preds = []
        all_bases = []
        all_targets = []
        total_loss = 0.0
        graph_reliances = []

        for batch in loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            pred_output = self.model(batch)

            loss, _ = self.loss_fn.compute(pred_output, batch['target'])
            total_loss += loss.item()

            all_preds.append(pred_output.y_hat.cpu())
            all_bases.append(pred_output.y_base.cpu())
            all_targets.append(batch['target'].cpu())
            graph_reliances.append(pred_output.graph_reliance.cpu())

        y_pred = torch.cat(all_preds).numpy()
        y_base = torch.cat(all_bases).numpy()
        y_true = torch.cat(all_targets).numpy()
        mean_graph_rel = torch.cat(graph_reliances).mean().item()

        metrics = compute_all_metrics(y_true, y_pred, self.task_type)
        base_metrics = compute_all_metrics(y_true, y_base, self.task_type)

        # Add base metrics with prefix
        for k, v in base_metrics.items():
            metrics[f'base_{k}'] = v

        metrics['val_loss'] = total_loss / len(loader)
        metrics['graph_reliance'] = mean_graph_rel

        return metrics

    def pretrain(self, train_loader, val_loader):
        """Pretraining: CMIB pretraining.

        Loss: L_base + lambda_clip * L_soft_clip
        Saves best.ckpt in the pretraining directory.
        """
        cfg = self.config['training']['pretrain']
        logger = self.logger
        logger.info("=" * 50)
        logger.info("Pretraining: CMIB Pretraining")
        logger.info(f"  Epochs: {cfg['epochs']}, LR: {cfg['lr']}")
        logger.info("  Loss: L_base + Soft-CLIP")
        logger.info("=" * 50)

        optimizer = self._build_optimizer(
            self.model.parameters(), lr=cfg['lr'],
            weight_decay=cfg['weight_decay'],
        )
        scheduler = self._build_scheduler(
            optimizer, cfg['epochs'], cfg.get('warmup_epochs', 5),
        )
        early_stop = EarlyStopping(
            patience=cfg['early_stopping_patience'],
            monitor=cfg['monitor'], mode=cfg['monitor_mode'],
        )
        checkpoint = ModelCheckpoint(
            self.checkpoint_dir, monitor=cfg['monitor'],
            mode=cfg['monitor_mode'],
        )

        for epoch in range(1, cfg['epochs'] + 1):
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            val_metrics = self._validate_epoch(val_loader)

            # Log
            logger.log_scalar('pretrain/train_loss', train_loss, epoch)
            logger.log_scalar('pretrain/val_rmse', val_metrics['rmse'], epoch)
            logger.log_scalar('pretrain/val_r2', val_metrics.get('r2', 0), epoch)
            logger.log_scalar('pretrain/val_pearson', val_metrics.get('pearson', 0), epoch)

            # Checkpoint
            monitor_score = val_metrics[cfg['monitor']]
            is_best = checkpoint.save(
                self.model, optimizer, scheduler, epoch, val_metrics,
                f'cmib_epoch{epoch}.ckpt',
            )
            checkpoint.save(
                self.model, optimizer, scheduler, epoch, val_metrics,
                'cmib_last.ckpt',
            )

            # Early stopping
            is_better = early_stop.check(monitor_score, epoch)
            status = '*' if is_better else ''
            logger.info(
                f"Epoch {epoch:3d}/{cfg['epochs']} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val RMSE: {val_metrics['rmse']:.4f} | "
                f"Val R2: {val_metrics.get('r2', 0):.4f}{status}"
            )

            if early_stop.should_stop:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        logger.info("Pretraining completed.")
        return val_metrics

    def train_joint(self, train_loader, val_loader, *, progress=None):
        """Joint training: Joint finetuning with differential learning rates.

        CMIB LR: 1e-5 (small), Evidence LR: 1e-4 (normal)
        Full combined loss.
        """
        cfg = self.config['training']['joint']
        logger = self.logger
        logger.info("=" * 50)
        logger.info("Joint training: Joint Finetuning")
        logger.info(f"  Epochs: {cfg['epochs']}")
        logger.info(f"  CMIB LR: {cfg['cmib_lr']}, Evidence LR: {cfg['evidence_lr']}")
        logger.info("=" * 50)

        # Unfreeze all
        self.model.cmib.unfreeze_all()

        # Differential learning rates
        cmib_params = list(self.model.cmib.parameters())
        other_params = [p for n, p in self.model.named_parameters()
                        if not n.startswith('cmib.')]

        optimizer = AdamW([
            {'params': cmib_params, 'lr': cfg['cmib_lr']},
            {'params': other_params, 'lr': cfg['evidence_lr']},
        ], weight_decay=cfg['weight_decay'])

        scheduler = self._build_scheduler(
            optimizer, cfg['epochs'], cfg.get('warmup_epochs', 3),
        )
        early_stop = EarlyStopping(
            patience=cfg['early_stopping_patience'],
            monitor=cfg['monitor'], mode=cfg['monitor_mode'],
        )
        checkpoint = ModelCheckpoint(
            self.checkpoint_dir, monitor=cfg['monitor'],
            mode=cfg['monitor_mode'],
        )

        start_epoch = 1
        val_metrics = {}
        if progress is not None:
            start_epoch, val_metrics = progress.restore(optimizer, scheduler, early_stop, checkpoint)

        stop_epoch = start_epoch if early_stop.should_stop else cfg['epochs'] + 1
        for epoch in range(start_epoch, stop_epoch):
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            val_metrics = self._validate_epoch(val_loader)

            logger.log_scalar('joint/train_loss', train_loss, epoch)
            logger.log_scalar('joint/val_rmse', val_metrics['rmse'], epoch)
            logger.log_scalar('joint/val_r2', val_metrics.get('r2', 0), epoch)
            logger.log_scalar('joint/graph_reliance',
                              val_metrics.get('graph_reliance', 0), epoch)

            monitor_score = val_metrics[cfg['monitor']]
            checkpoint.save(
                self.model, optimizer, scheduler, epoch, val_metrics,
                f'mechsyn_epoch{epoch}.ckpt',
            )

            is_better = early_stop.check(monitor_score, epoch)
            status = '*' if is_better else ''
            logger.info(
                f"Epoch {epoch:3d}/{cfg['epochs']} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val RMSE: {val_metrics['rmse']:.4f} | "
                f"Val R2: {val_metrics.get('r2', 0):.4f}{status}"
            )

            if progress is not None:
                progress.save(epoch, cfg['epochs'], val_metrics, optimizer, scheduler, early_stop)

            if early_stop.should_stop:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        logger.info("Joint training completed.")
        return val_metrics
