"""
Analytics module for HRM training and evaluation.

Provides tools for tracking training metrics, analyzing ACT halting patterns,
detecting convergence, profiling model complexity, and comparing experiments.
"""

import math
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


class TrainingMetricsTracker:
    """Track and analyze training metrics over time."""

    def __init__(self):
        """Initialize the metrics tracker."""
        self._metrics: Dict[str, List[Tuple[int, float]]] = defaultdict(list)

    def record_step(self, step: int, metrics: dict) -> None:
        """
        Record metrics for a training step.

        Args:
            step: Training step number
            metrics: Dictionary of metric_name -> value
        """
        for name, value in metrics.items():
            self._metrics[name].append((step, float(value)))

    def get_metric_history(self, metric_name: str) -> List[Tuple[int, float]]:
        """
        Get (step, value) pairs for a metric.

        Args:
            metric_name: Name of the metric

        Returns:
            List of (step, value) tuples
        """
        return list(self._metrics.get(metric_name, []))

    def get_moving_average(self, metric_name: str, window: int = 50) -> List[Tuple[int, float]]:
        """
        Get smoothed metric using moving average.

        Args:
            metric_name: Name of the metric
            window: Window size for averaging

        Returns:
            List of (step, smoothed_value) tuples
        """
        history = self._metrics.get(metric_name, [])
        if not history:
            return []

        result = []
        for i in range(len(history)):
            start = max(0, i - window + 1)
            values = [v for _, v in history[start:i+1]]
            avg = sum(values) / len(values)
            result.append((history[i][0], avg))

        return result

    def get_best(self, metric_name: str, mode: str = 'min') -> Tuple[int, float]:
        """
        Get best (step, value) for a metric.

        Args:
            metric_name: Name of the metric
            mode: 'min' or 'max'

        Returns:
            (step, value) tuple for best metric

        Raises:
            ValueError: If metric not found or mode invalid
        """
        history = self._metrics.get(metric_name, [])
        if not history:
            raise ValueError(f"No data for metric '{metric_name}'")

        if mode == 'min':
            return min(history, key=lambda x: x[1])
        elif mode == 'max':
            return max(history, key=lambda x: x[1])
        else:
            raise ValueError(f"Invalid mode '{mode}', must be 'min' or 'max'")

    def get_improvement_rate(self, metric_name: str, window: int = 100) -> float:
        """
        Calculate rate of improvement (change per step).

        Args:
            metric_name: Name of the metric
            window: Window size for linear regression

        Returns:
            Slope (rate of change per step)
        """
        history = self._metrics.get(metric_name, [])
        if len(history) < 2:
            return 0.0

        # Use last 'window' points for linear regression
        recent = history[-window:] if len(history) > window else history

        n = len(recent)
        sum_x = sum(step for step, _ in recent)
        sum_y = sum(val for _, val in recent)
        sum_xy = sum(step * val for step, val in recent)
        sum_x2 = sum(step ** 2 for step, _ in recent)

        # Linear regression slope
        denominator = n * sum_x2 - sum_x ** 2
        if abs(denominator) < 1e-10:
            return 0.0

        slope = (n * sum_xy - sum_x * sum_y) / denominator
        return slope

    def get_summary(self) -> dict:
        """
        Get summary statistics for all tracked metrics.

        Returns:
            Dictionary with summary for each metric
        """
        summary = {}
        for name in self._metrics:
            history = self._metrics[name]
            if not history:
                continue

            values = [v for _, v in history]
            summary[name] = {
                'count': len(values),
                'min': min(values),
                'max': max(values),
                'mean': sum(values) / len(values),
                'latest': values[-1],
                'improvement_rate': self.get_improvement_rate(name),
            }

        return summary


class HaltingAnalyzer:
    """Analyze ACT (Adaptive Computation Time) halting patterns."""

    def __init__(self, halt_max_steps: int):
        """
        Initialize the halting analyzer.

        Args:
            halt_max_steps: Maximum allowed halting steps
        """
        self.halt_max_steps = halt_max_steps
        self._step_counts: Dict[int, int] = defaultdict(int)
        self._step_correct: Dict[int, List[bool]] = defaultdict(list)

    def record_halting(self, batch_steps: List[int], batch_correct: List[bool]) -> None:
        """
        Record halting steps and correctness for a batch.

        Args:
            batch_steps: List of halting steps for each sample
            batch_correct: List of correctness flags for each sample
        """
        if len(batch_steps) != len(batch_correct):
            raise ValueError("batch_steps and batch_correct must have same length")

        for steps, correct in zip(batch_steps, batch_correct):
            self._step_counts[steps] += 1
            self._step_correct[steps].append(correct)

    def get_step_distribution(self) -> Dict[int, int]:
        """
        Get distribution of halting steps.

        Returns:
            Dictionary mapping step -> count
        """
        return dict(self._step_counts)

    def get_accuracy_by_step(self) -> Dict[int, float]:
        """
        Get accuracy broken down by halting step.

        Returns:
            Dictionary mapping step -> accuracy
        """
        result = {}
        for step, correct_list in self._step_correct.items():
            if correct_list:
                result[step] = sum(correct_list) / len(correct_list)
        return result

    def get_mean_steps(self) -> float:
        """
        Get average halting steps.

        Returns:
            Mean number of steps
        """
        if not self._step_counts:
            return 0.0

        total_samples = sum(self._step_counts.values())
        weighted_sum = sum(step * count for step, count in self._step_counts.items())
        return weighted_sum / total_samples

    def get_early_halt_rate(self, threshold_ratio: float = 0.5) -> float:
        """
        Get fraction of samples halting before threshold.

        Args:
            threshold_ratio: Fraction of max_steps (e.g., 0.5 = half)

        Returns:
            Fraction of samples halting early
        """
        if not self._step_counts:
            return 0.0

        threshold = threshold_ratio * self.halt_max_steps
        total = sum(self._step_counts.values())
        early = sum(count for step, count in self._step_counts.items() if step < threshold)
        return early / total

    def get_correlation(self) -> float:
        """
        Get Pearson correlation between steps and correctness.
        Negative correlation means fewer steps -> higher accuracy.

        Returns:
            Pearson correlation coefficient
        """
        all_steps = []
        all_correct = []

        for step, correct_list in self._step_correct.items():
            for correct in correct_list:
                all_steps.append(step)
                all_correct.append(1.0 if correct else 0.0)

        if len(all_steps) < 2:
            return 0.0

        n = len(all_steps)
        mean_steps = sum(all_steps) / n
        mean_correct = sum(all_correct) / n

        numerator = sum((s - mean_steps) * (c - mean_correct)
                       for s, c in zip(all_steps, all_correct))

        var_steps = sum((s - mean_steps) ** 2 for s in all_steps)
        var_correct = sum((c - mean_correct) ** 2 for c in all_correct)

        denominator = math.sqrt(var_steps * var_correct)

        if abs(denominator) < 1e-10:
            return 0.0

        return numerator / denominator

    def get_summary(self) -> dict:
        """
        Get comprehensive halting analysis.

        Returns:
            Dictionary with halting statistics
        """
        if not self._step_counts:
            return {
                'total_samples': 0,
                'mean_steps': 0.0,
                'early_halt_rate': 0.0,
                'correlation': 0.0,
                'step_distribution': {},
                'accuracy_by_step': {},
            }

        return {
            'total_samples': sum(self._step_counts.values()),
            'mean_steps': self.get_mean_steps(),
            'early_halt_rate': self.get_early_halt_rate(),
            'correlation': self.get_correlation(),
            'step_distribution': self.get_step_distribution(),
            'accuracy_by_step': self.get_accuracy_by_step(),
        }


class ConvergenceDetector:
    """Detect training convergence or divergence."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4,
                 divergence_threshold: float = 2.0):
        """
        Initialize convergence detector.

        Args:
            patience: Number of steps without improvement before declaring convergence
            min_delta: Minimum change to count as improvement
            divergence_threshold: Multiplier for divergence detection
        """
        self.patience = patience
        self.min_delta = min_delta
        self.divergence_threshold = divergence_threshold

        self._history: List[float] = []
        self._best_value: Optional[float] = None
        self._best_step: int = 0
        self._plateau_count: int = 0
        self._state: str = 'training'

    def update(self, value: float) -> str:
        """
        Update with new loss value and return current state.

        Args:
            value: Current loss value

        Returns:
            State: 'converging', 'diverging', 'plateau', or 'training'
        """
        self._history.append(value)
        current_step = len(self._history) - 1

        # Initialize best value
        if self._best_value is None:
            self._best_value = value
            self._best_step = current_step
            return 'training'

        # Check for improvement
        if value < self._best_value - self.min_delta:
            self._best_value = value
            self._best_step = current_step
            self._plateau_count = 0
            self._state = 'training'

        # Check for divergence
        elif value > self._best_value * self.divergence_threshold:
            self._state = 'diverging'

        # Check for plateau/convergence
        else:
            steps_without_improvement = current_step - self._best_step
            if steps_without_improvement >= self.patience:
                self._state = 'converging'
            elif abs(value - self._best_value) < self.min_delta:
                self._plateau_count += 1
                if self._plateau_count >= 3:
                    self._state = 'plateau'

        return self._state

    def is_converged(self) -> bool:
        """
        Check if training has converged.

        Returns:
            True if converged, False otherwise
        """
        return self._state == 'converging'

    def get_plateau_count(self) -> int:
        """
        Get number of plateau detections.

        Returns:
            Plateau count
        """
        return self._plateau_count

    def get_best_value(self) -> float:
        """
        Get best loss value seen.

        Returns:
            Best loss value, or infinity if no data
        """
        return self._best_value if self._best_value is not None else float('inf')

    def get_summary(self) -> dict:
        """
        Get convergence state and history.

        Returns:
            Dictionary with convergence information
        """
        return {
            'state': self._state,
            'best_value': self.get_best_value(),
            'best_step': self._best_step,
            'steps_since_improvement': len(self._history) - 1 - self._best_step if self._history else 0,
            'plateau_count': self._plateau_count,
            'total_steps': len(self._history),
        }


class ModelProfiler:
    """Estimate model complexity without GPU/torch."""

    def __init__(self, hidden_size: int, num_heads: int, h_layers: int, l_layers: int,
                 h_cycles: int, l_cycles: int, vocab_size: int, seq_len: int,
                 expansion: float = 2.667):
        """
        Initialize model profiler.

        Args:
            hidden_size: Hidden dimension size
            num_heads: Number of attention heads
            h_layers: Number of H-level transformer layers
            l_layers: Number of L-level transformer layers
            h_cycles: Number of H-level cycles
            l_cycles: Number of L-level cycles per H-cycle
            vocab_size: Vocabulary size
            seq_len: Sequence length
            expansion: MLP expansion ratio (typically ~2.667 for GPT-style)
        """
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.h_layers = h_layers
        self.l_layers = l_layers
        self.h_cycles = h_cycles
        self.l_cycles = l_cycles
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.expansion = expansion

    def count_parameters(self) -> dict:
        """
        Count parameters for each component.

        Returns:
            Dictionary with parameter counts
        """
        d = self.hidden_size
        mlp_hidden = int(d * self.expansion)

        # Embedding layer
        embedding_params = self.vocab_size * d

        # Single transformer layer params
        # Attention: Q, K, V projections + output projection
        attn_params = 4 * d * d
        # MLP: two linear layers
        mlp_params = d * mlp_hidden + mlp_hidden * d
        # Layer norms (2 per layer)
        ln_params = 2 * d * 2  # weight + bias

        layer_params = attn_params + mlp_params + ln_params

        # H-level and L-level transformers
        h_level_params = self.h_layers * layer_params
        l_level_params = self.l_layers * layer_params

        # LM head (unembedding)
        lm_head_params = d * self.vocab_size

        # Q-value head (binary classification: halt vs continue)
        q_head_params = d * 2

        total = (embedding_params + h_level_params + l_level_params +
                lm_head_params + q_head_params)

        return {
            'embedding': embedding_params,
            'h_level': h_level_params,
            'l_level': l_level_params,
            'lm_head': lm_head_params,
            'q_head': q_head_params,
            'total': total,
        }

    def estimate_flops_per_step(self) -> dict:
        """
        Estimate FLOPs per forward pass (single iteration).

        Returns:
            Dictionary with FLOP estimates
        """
        d = self.hidden_size
        n = self.seq_len
        mlp_hidden = int(d * self.expansion)

        # Attention FLOPs per layer
        # QKV projections: 3 * (2 * n * d * d)
        # Attention scores: 2 * n * n * d
        # Attention output: 2 * n * n * d + 2 * n * d * d
        attn_flops = 3 * 2 * n * d * d + 2 * n * n * d + 2 * n * n * d + 2 * n * d * d
        attn_flops = 8 * n * d * d + 4 * n * n * d

        # MLP FLOPs per layer
        # Two linear transformations
        mlp_flops = 2 * n * d * mlp_hidden + 2 * n * mlp_hidden * d
        mlp_flops = 4 * n * d * mlp_hidden

        layer_flops = attn_flops + mlp_flops

        # Total FLOPs for H and L levels
        h_flops = self.h_layers * layer_flops
        l_flops = self.l_layers * layer_flops

        # LM head and Q head
        lm_head_flops = 2 * n * d * self.vocab_size
        q_head_flops = 2 * n * d * 2

        total_flops = h_flops + l_flops + lm_head_flops + q_head_flops

        return {
            'attention_per_layer': attn_flops,
            'mlp_per_layer': mlp_flops,
            'h_level': h_flops,
            'l_level': l_flops,
            'total': total_flops,
        }

    def estimate_flops_per_iteration(self) -> int:
        """
        Estimate total FLOPs including all H/L cycles.

        Returns:
            Total FLOPs per full iteration
        """
        step_flops = self.estimate_flops_per_step()['total']
        # Each H-cycle runs L-level L_cycles times
        total_iterations = self.h_cycles * (1 + self.l_cycles)
        return step_flops * total_iterations

    def estimate_memory_bytes(self, batch_size: int, dtype_bytes: int = 2) -> dict:
        """
        Estimate memory usage.

        Args:
            batch_size: Batch size
            dtype_bytes: Bytes per parameter (2 for fp16, 4 for fp32)

        Returns:
            Dictionary with memory estimates in bytes
        """
        params = self.count_parameters()['total']
        params_bytes = params * dtype_bytes

        # Activation memory (rough estimate)
        # Per layer: attention (Q, K, V, scores) + MLP hidden + residuals
        d = self.hidden_size
        n = self.seq_len
        b = batch_size
        mlp_hidden = int(d * self.expansion)

        # Attention activations: Q, K, V (b, n, d each) + scores (b, heads, n, n)
        attn_activations = 3 * b * n * d + b * self.num_heads * n * n
        # MLP activations
        mlp_activations = b * n * mlp_hidden

        layer_activations = (attn_activations + mlp_activations) * dtype_bytes
        total_activations = (self.h_layers + self.l_layers) * layer_activations

        return {
            'parameters': params_bytes,
            'activations': total_activations,
            'total': params_bytes + total_activations,
        }

    def get_summary(self) -> dict:
        """
        Get comprehensive model profile.

        Returns:
            Dictionary with all profile information
        """
        params = self.count_parameters()
        flops = self.estimate_flops_per_step()
        total_flops = self.estimate_flops_per_iteration()
        memory = self.estimate_memory_bytes(batch_size=1)

        return {
            'parameters': params,
            'flops_per_step': flops,
            'flops_per_iteration': total_flops,
            'memory_bytes': memory,
            'config': {
                'hidden_size': self.hidden_size,
                'num_heads': self.num_heads,
                'h_layers': self.h_layers,
                'l_layers': self.l_layers,
                'h_cycles': self.h_cycles,
                'l_cycles': self.l_cycles,
                'vocab_size': self.vocab_size,
                'seq_len': self.seq_len,
            }
        }


class ExperimentComparer:
    """Compare multiple training runs."""

    def __init__(self):
        """Initialize the experiment comparer."""
        self._runs: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}

    def add_run(self, name: str, metrics: Dict[str, List[Tuple[int, float]]]) -> None:
        """
        Add a training run.

        Args:
            name: Name identifier for the run
            metrics: Dictionary of metric_name -> [(step, value), ...]
        """
        self._runs[name] = metrics

    def compare_metric(self, metric_name: str) -> dict:
        """
        Compare runs on a specific metric.

        Args:
            metric_name: Name of the metric to compare

        Returns:
            Dictionary with comparison results
        """
        if not self._runs:
            return {}

        comparison = {}
        for run_name, metrics in self._runs.items():
            if metric_name not in metrics:
                continue

            history = metrics[metric_name]
            if not history:
                continue

            values = [v for _, v in history]
            comparison[run_name] = {
                'best': min(values),
                'final': values[-1],
                'convergence_step': self._find_convergence_step(history),
                'mean': sum(values) / len(values),
            }

        return comparison

    def _find_convergence_step(self, history: List[Tuple[int, float]],
                              window: int = 10, threshold: float = 0.01) -> Optional[int]:
        """
        Find step where metric converged (stopped improving significantly).

        Args:
            history: List of (step, value) tuples
            window: Window to check for stability
            threshold: Relative change threshold

        Returns:
            Convergence step or None
        """
        if len(history) < window:
            return None

        for i in range(window, len(history)):
            recent = history[i-window:i]
            values = [v for _, v in recent]
            mean_val = sum(values) / len(values)

            if mean_val == 0:
                continue

            max_change = max(abs(v - mean_val) / abs(mean_val) for v in values)
            if max_change < threshold:
                return history[i][0]

        return None

    def rank_runs(self, metric_name: str, mode: str = 'min') -> List[Tuple[str, float]]:
        """
        Rank runs by best metric value.

        Args:
            metric_name: Name of the metric
            mode: 'min' or 'max'

        Returns:
            List of (run_name, best_value) tuples, sorted
        """
        results = []
        for run_name, metrics in self._runs.items():
            if metric_name not in metrics:
                continue

            history = metrics[metric_name]
            if not history:
                continue

            values = [v for _, v in history]
            best = min(values) if mode == 'min' else max(values)
            results.append((run_name, best))

        reverse = (mode == 'max')
        results.sort(key=lambda x: x[1], reverse=reverse)
        return results

    def get_summary(self) -> dict:
        """
        Get cross-run comparison summary.

        Returns:
            Dictionary with summary for all runs
        """
        if not self._runs:
            return {}

        # Collect all unique metric names
        all_metrics = set()
        for metrics in self._runs.values():
            all_metrics.update(metrics.keys())

        summary = {
            'num_runs': len(self._runs),
            'run_names': list(self._runs.keys()),
            'metrics': list(all_metrics),
        }

        # Add per-metric comparisons
        for metric in all_metrics:
            summary[f'{metric}_comparison'] = self.compare_metric(metric)

        return summary
