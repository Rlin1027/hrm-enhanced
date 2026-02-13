"""
Advanced algorithmic components for hierarchical reasoning models.

Provides ACT controllers, learning rate schedulers, gradient analyzers,
stablemax activation, ensemble predictors, and curriculum schedulers.
All implementations are pure Python for maximum portability.
"""

import math
import random
from typing import Dict, List, Optional, Tuple


class AdaptiveComputationController:
    """Advanced ACT strategies beyond simple Q-learning."""

    def __init__(self, max_steps: int, strategy: str = 'q_learning'):
        """
        Initialize ACT controller.

        Args:
            max_steps: Maximum reasoning steps allowed
            strategy: One of 'q_learning', 'entropy', 'confidence', 'fixed'
        """
        self.max_steps = max_steps
        self.strategy = strategy
        self.total_calls = 0
        self.total_halts = 0
        self.total_steps = 0

    def should_halt(
        self,
        step: int,
        q_halt: float,
        q_continue: float,
        confidence: float = 0.0,
        entropy: float = 0.0
    ) -> bool:
        """
        Determine if should halt at current step.

        Args:
            step: Current step number (0-indexed)
            q_halt: Q-value for halting action
            q_continue: Q-value for continuing action
            confidence: Prediction confidence (0 to 1)
            entropy: Prediction entropy (higher = less certain)

        Returns:
            True if should halt, False otherwise
        """
        self.total_calls += 1

        # Always halt at max steps
        if step >= self.max_steps - 1:
            self.total_halts += 1
            self.total_steps += step + 1
            return True

        if self.strategy == 'q_learning':
            should_halt = q_halt > q_continue
        elif self.strategy == 'entropy':
            # Halt when entropy is low (confident)
            should_halt = entropy < 0.5
        elif self.strategy == 'confidence':
            # Halt when confidence is high
            should_halt = confidence > 0.8
        elif self.strategy == 'fixed':
            # Halt at fixed step (max_steps // 2)
            should_halt = step >= self.max_steps // 2
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        if should_halt:
            self.total_halts += 1
            self.total_steps += step + 1

        return should_halt

    def get_exploration_action(
        self,
        step: int,
        exploration_prob: float,
        seed: Optional[int] = None
    ) -> int:
        """
        Return min steps to force (epsilon-greedy exploration).

        Args:
            step: Current step number
            exploration_prob: Probability of exploration (epsilon)
            seed: Random seed for reproducibility

        Returns:
            Minimum steps to force before allowing halt
        """
        if seed is not None:
            random.seed(seed)

        if random.random() < exploration_prob:
            # Explore: force random number of steps
            return random.randint(0, self.max_steps - 1)
        else:
            # Exploit: allow immediate halt
            return 0

    def compute_target_q(
        self,
        reward: float,
        next_q_halt: float,
        next_q_continue: float,
        discount: float = 0.99
    ) -> float:
        """
        Compute target Q value for training (bootstrap).

        Args:
            reward: Immediate reward
            next_q_halt: Q-value for halt in next state
            next_q_continue: Q-value for continue in next state
            discount: Discount factor (gamma)

        Returns:
            Target Q value
        """
        next_q_max = max(next_q_halt, next_q_continue)
        return reward + discount * next_q_max

    def get_stats(self) -> Dict:
        """Get halting statistics."""
        avg_step = self.total_steps / self.total_halts if self.total_halts > 0 else 0.0
        return {
            'total_calls': self.total_calls,
            'total_halts': self.total_halts,
            'total_steps': self.total_steps,
            'avg_step': avg_step,
            'halt_rate': self.total_halts / self.total_calls if self.total_calls > 0 else 0.0
        }


class HierarchicalScheduler:
    """Learning rate scheduling with hierarchy awareness."""

    def __init__(
        self,
        base_lr: float,
        warmup_steps: int,
        total_steps: int,
        min_ratio: float = 0.0,
        strategy: str = 'cosine'
    ):
        """
        Initialize LR scheduler.

        Args:
            base_lr: Peak learning rate
            warmup_steps: Number of warmup steps
            total_steps: Total training steps
            min_ratio: Minimum LR as ratio of base_lr
            strategy: One of 'cosine', 'linear', 'step', 'polynomial'
        """
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_ratio = min_ratio
        self.strategy = strategy

        # Level-specific multipliers
        self.level_multipliers = {
            'h_level': 1.0,
            'l_level': 1.0,
            'embedding': 0.1,
            'head': 0.5
        }

    def get_lr(self, step: int) -> float:
        """Get learning rate at step."""
        # Warmup phase
        if step < self.warmup_steps:
            warmup_factor = (step + 1) / self.warmup_steps
            return self.base_lr * warmup_factor

        # Post-warmup phase
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, progress)

        if self.strategy == 'cosine':
            lr_factor = self.min_ratio + (1.0 - self.min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
        elif self.strategy == 'linear':
            lr_factor = self.min_ratio + (1.0 - self.min_ratio) * (1.0 - progress)
        elif self.strategy == 'step':
            # Step decay at 50% and 75%
            if progress < 0.5:
                lr_factor = 1.0
            elif progress < 0.75:
                lr_factor = 0.1
            else:
                lr_factor = 0.01
        elif self.strategy == 'polynomial':
            # Polynomial decay (power=2)
            lr_factor = self.min_ratio + (1.0 - self.min_ratio) * (1.0 - progress) ** 2
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        return self.base_lr * lr_factor

    def get_lr_for_level(self, step: int, level: str) -> float:
        """Get LR with level-specific multiplier."""
        base = self.get_lr(step)
        multiplier = self.level_multipliers.get(level, 1.0)
        return base * multiplier

    def set_level_multiplier(self, level: str, multiplier: float):
        """Set custom multiplier for a level."""
        self.level_multipliers[level] = multiplier

    def warmup_fraction(self, step: int) -> float:
        """How far through warmup (0 to 1)."""
        if self.warmup_steps == 0:
            return 1.0
        return min(1.0, (step + 1) / self.warmup_steps)


class GradientAnalyzer:
    """Analyze gradient flow through hierarchical levels."""

    def __init__(self, h_layers: int, l_layers: int):
        """
        Initialize with architecture.

        Args:
            h_layers: Number of H-level layers
            l_layers: Number of L-level layers
        """
        self.h_layers = h_layers
        self.l_layers = l_layers
        self.gradients = {}  # layer_name -> list of (norm, mean, std)

    def record_gradients(
        self,
        layer_name: str,
        grad_norm: float,
        grad_mean: float,
        grad_std: float
    ):
        """Record gradient statistics for a layer."""
        if layer_name not in self.gradients:
            self.gradients[layer_name] = []
        self.gradients[layer_name].append((grad_norm, grad_mean, grad_std))

    def detect_vanishing(self, threshold: float = 1e-7) -> List[str]:
        """Detect layers with vanishing gradients."""
        vanishing = []
        for layer_name, grads in self.gradients.items():
            if not grads:
                continue
            # Average gradient norm
            avg_norm = sum(g[0] for g in grads) / len(grads)
            if avg_norm < threshold:
                vanishing.append(layer_name)
        return vanishing

    def detect_exploding(self, threshold: float = 100.0) -> List[str]:
        """Detect layers with exploding gradients."""
        exploding = []
        for layer_name, grads in self.gradients.items():
            if not grads:
                continue
            # Average gradient norm
            avg_norm = sum(g[0] for g in grads) / len(grads)
            if avg_norm > threshold:
                exploding.append(layer_name)
        return exploding

    def get_flow_summary(self) -> Dict:
        """Summary of gradient flow per level."""
        h_norms = []
        l_norms = []
        other_norms = []

        for layer_name, grads in self.gradients.items():
            if not grads:
                continue
            avg_norm = sum(g[0] for g in grads) / len(grads)

            if 'h_level' in layer_name.lower():
                h_norms.append(avg_norm)
            elif 'l_level' in layer_name.lower():
                l_norms.append(avg_norm)
            else:
                other_norms.append(avg_norm)

        return {
            'h_level': {
                'count': len(h_norms),
                'mean_norm': sum(h_norms) / len(h_norms) if h_norms else 0.0,
                'max_norm': max(h_norms) if h_norms else 0.0,
                'min_norm': min(h_norms) if h_norms else 0.0
            },
            'l_level': {
                'count': len(l_norms),
                'mean_norm': sum(l_norms) / len(l_norms) if l_norms else 0.0,
                'max_norm': max(l_norms) if l_norms else 0.0,
                'min_norm': min(l_norms) if l_norms else 0.0
            },
            'other': {
                'count': len(other_norms),
                'mean_norm': sum(other_norms) / len(other_norms) if other_norms else 0.0,
                'max_norm': max(other_norms) if other_norms else 0.0,
                'min_norm': min(other_norms) if other_norms else 0.0
            }
        }

    def get_health_report(self) -> Dict:
        """Overall gradient health (healthy/warning/critical for each level)."""
        summary = self.get_flow_summary()

        def classify_health(mean_norm):
            if mean_norm < 1e-7:
                return 'critical'
            elif mean_norm < 1e-5:
                return 'warning'
            elif mean_norm > 100.0:
                return 'critical'
            elif mean_norm > 10.0:
                return 'warning'
            else:
                return 'healthy'

        return {
            'h_level': classify_health(summary['h_level']['mean_norm']),
            'l_level': classify_health(summary['l_level']['mean_norm']),
            'other': classify_health(summary['other']['mean_norm']),
            'overall': 'healthy' if all(
                classify_health(summary[level]['mean_norm']) == 'healthy'
                for level in ['h_level', 'l_level', 'other']
            ) else 'warning'
        }


class StableMaxComputer:
    """Pure Python implementation of StableMax activation."""

    @staticmethod
    def s(x: float) -> float:
        """
        The s(x) function: 1/(1-x) if x<0, x+1 if x>=0.

        This is a monotonically increasing function that maps
        R -> (0, infinity), similar to exp(x) but more stable.
        """
        if x < 0:
            return 1.0 / (1.0 - x)
        else:
            return x + 1.0

    @staticmethod
    def stablemax(logits: List[float]) -> List[float]:
        """
        Convert logits to probabilities using stablemax.

        Args:
            logits: List of logit values

        Returns:
            List of probabilities (sum to 1.0)
        """
        if not logits:
            return []

        # Subtract max for numerical stability
        max_logit = max(logits)
        shifted = [x - max_logit for x in logits]

        # Apply s(x)
        s_values = [StableMaxComputer.s(x) for x in shifted]

        # Normalize
        total = sum(s_values)
        return [v / total for v in s_values]

    @staticmethod
    def log_stablemax(logits: List[float]) -> List[float]:
        """
        Log-probabilities using stablemax.

        Args:
            logits: List of logit values

        Returns:
            List of log-probabilities
        """
        probs = StableMaxComputer.stablemax(logits)
        return [math.log(p) if p > 0 else -float('inf') for p in probs]

    @staticmethod
    def cross_entropy(logits: List[float], target_index: int) -> float:
        """
        StableMax cross entropy loss.

        Args:
            logits: List of logit values
            target_index: Index of correct class

        Returns:
            Cross entropy loss (negative log probability)
        """
        log_probs = StableMaxComputer.log_stablemax(logits)
        return -log_probs[target_index]

    @staticmethod
    def compare_with_softmax(logits: List[float]) -> Dict:
        """
        Compare stablemax vs softmax outputs.

        Args:
            logits: List of logit values

        Returns:
            Dict with both outputs and difference metrics
        """
        # StableMax
        stablemax_probs = StableMaxComputer.stablemax(logits)

        # Softmax
        max_logit = max(logits)
        shifted = [x - max_logit for x in logits]
        exp_values = [math.exp(x) for x in shifted]
        exp_sum = sum(exp_values)
        softmax_probs = [v / exp_sum for v in exp_values]

        # Difference metrics
        abs_diffs = [abs(s - sm) for s, sm in zip(stablemax_probs, softmax_probs)]

        return {
            'stablemax': stablemax_probs,
            'softmax': softmax_probs,
            'max_abs_diff': max(abs_diffs),
            'mean_abs_diff': sum(abs_diffs) / len(abs_diffs),
            'kl_divergence': sum(
                sm * math.log(sm / s) if sm > 0 and s > 0 else 0.0
                for sm, s in zip(softmax_probs, stablemax_probs)
            )
        }


class EnsemblePredictor:
    """Combine predictions from multiple reasoning steps."""

    def __init__(self, aggregation: str = 'majority_vote'):
        """
        Initialize ensemble predictor.

        Args:
            aggregation: One of 'majority_vote', 'weighted_average', 'last', 'best_confidence'
        """
        self.aggregation = aggregation
        self.predictions = []  # (step, predictions, confidence)

    def add_prediction(self, step: int, predictions: List[int], confidence: float):
        """
        Add predictions from one reasoning step.

        Args:
            step: Step number
            predictions: List of predicted class indices
            confidence: Confidence score for this prediction
        """
        self.predictions.append((step, predictions, confidence))

    def predict(self) -> List[int]:
        """Get final aggregated predictions."""
        if not self.predictions:
            return []

        if self.aggregation == 'last':
            return self.predictions[-1][1]

        if self.aggregation == 'best_confidence':
            best_idx = max(range(len(self.predictions)), key=lambda i: self.predictions[i][2])
            return self.predictions[best_idx][1]

        # For majority_vote and weighted_average, need position-wise aggregation
        num_positions = len(self.predictions[0][1])
        result = []

        for pos in range(num_positions):
            votes = {}

            for step, preds, conf in self.predictions:
                pred = preds[pos]
                weight = conf if self.aggregation == 'weighted_average' else 1.0
                votes[pred] = votes.get(pred, 0.0) + weight

            # Select class with highest vote
            winner = max(votes.items(), key=lambda x: x[1])[0]
            result.append(winner)

        return result

    def get_agreement_score(self) -> float:
        """Fraction of positions where all steps agree."""
        if not self.predictions:
            return 0.0

        num_positions = len(self.predictions[0][1])
        agreements = 0

        for pos in range(num_positions):
            values = [preds[pos] for _, preds, _ in self.predictions]
            if len(set(values)) == 1:
                agreements += 1

        return agreements / num_positions

    def get_step_weights(self) -> List[float]:
        """Weight assigned to each step."""
        if self.aggregation == 'last':
            weights = [0.0] * len(self.predictions)
            weights[-1] = 1.0
            return weights
        elif self.aggregation == 'best_confidence':
            weights = [0.0] * len(self.predictions)
            best_idx = max(range(len(self.predictions)), key=lambda i: self.predictions[i][2])
            weights[best_idx] = 1.0
            return weights
        elif self.aggregation == 'weighted_average':
            confs = [conf for _, _, conf in self.predictions]
            total = sum(confs)
            return [c / total if total > 0 else 0.0 for c in confs]
        else:  # majority_vote
            return [1.0 / len(self.predictions)] * len(self.predictions)

    def reset(self):
        """Clear predictions."""
        self.predictions = []


class CurriculumScheduler:
    """Schedule puzzle difficulty during training."""

    def __init__(self, total_steps: int, strategy: str = 'linear'):
        """
        Initialize curriculum scheduler.

        Args:
            total_steps: Total training steps
            strategy: One of 'linear', 'step', 'exponential', 'self_paced'
        """
        self.total_steps = total_steps
        self.strategy = strategy
        self.current_accuracy = 0.0
        self.accuracy_threshold = 0.8

    def get_difficulty(self, step: int) -> float:
        """
        Get target difficulty (0.0 to 1.0) at step.

        0.0 = easiest, 1.0 = hardest
        """
        progress = min(1.0, step / self.total_steps)

        if self.strategy == 'linear':
            return progress
        elif self.strategy == 'step':
            # Step increases at 33% and 66%
            if progress < 0.33:
                return 0.33
            elif progress < 0.66:
                return 0.66
            else:
                return 1.0
        elif self.strategy == 'exponential':
            # Exponential growth
            return progress ** 2
        elif self.strategy == 'self_paced':
            # Increase difficulty only when accuracy is high
            if self.current_accuracy > self.accuracy_threshold:
                return min(1.0, progress * 1.5)
            else:
                return min(1.0, progress * 0.5)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def filter_puzzles(self, step: int, puzzle_difficulties: List[float]) -> List[int]:
        """
        Return indices of puzzles matching current difficulty.

        Args:
            step: Current training step
            puzzle_difficulties: Difficulty rating (0.0 to 1.0) for each puzzle

        Returns:
            List of puzzle indices to include
        """
        target = self.get_difficulty(step)
        window = 0.3  # Accept puzzles within ±0.3 of target

        indices = []
        for i, diff in enumerate(puzzle_difficulties):
            if abs(diff - target) <= window:
                indices.append(i)

        # Always include at least one puzzle
        if not indices:
            # Find closest
            closest_idx = min(range(len(puzzle_difficulties)),
                            key=lambda i: abs(puzzle_difficulties[i] - target))
            indices.append(closest_idx)

        return indices

    def update_performance(self, accuracy: float):
        """For self-paced, update based on model performance."""
        self.current_accuracy = accuracy

    def get_summary(self) -> Dict:
        """Curriculum state."""
        return {
            'strategy': self.strategy,
            'total_steps': self.total_steps,
            'current_accuracy': self.current_accuracy,
            'accuracy_threshold': self.accuracy_threshold
        }
