"""
Tests for hrm_enhanced.analytics module.

Comprehensive tests covering all analytics classes and edge cases.
"""

import pytest
import math
from hrm_enhanced.analytics import (
    TrainingMetricsTracker,
    HaltingAnalyzer,
    ConvergenceDetector,
    ModelProfiler,
    ExperimentComparer,
)


class TestTrainingMetricsTracker:
    """Tests for TrainingMetricsTracker."""

    def test_record_and_retrieve_single_metric(self):
        """Test recording and retrieving a single metric."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'loss': 1.5})
        tracker.record_step(1, {'loss': 1.2})
        tracker.record_step(2, {'loss': 0.9})

        history = tracker.get_metric_history('loss')
        assert len(history) == 3
        assert history[0] == (0, 1.5)
        assert history[2] == (2, 0.9)

    def test_record_multiple_metrics(self):
        """Test recording multiple metrics simultaneously."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'loss': 1.5, 'accuracy': 0.6, 'lr': 1e-4})

        assert len(tracker.get_metric_history('loss')) == 1
        assert len(tracker.get_metric_history('accuracy')) == 1
        assert len(tracker.get_metric_history('lr')) == 1

    def test_empty_metric_history(self):
        """Test retrieving non-existent metric."""
        tracker = TrainingMetricsTracker()
        history = tracker.get_metric_history('nonexistent')
        assert history == []

    def test_moving_average_basic(self):
        """Test moving average calculation."""
        tracker = TrainingMetricsTracker()
        for i in range(10):
            tracker.record_step(i, {'loss': float(i)})

        smoothed = tracker.get_moving_average('loss', window=3)
        assert len(smoothed) == 10
        # At step 2: avg of [0, 1, 2] = 1.0
        assert smoothed[2][1] == 1.0
        # At step 5: avg of [3, 4, 5] = 4.0
        assert smoothed[5][1] == 4.0

    def test_moving_average_window_larger_than_data(self):
        """Test moving average when window exceeds data size."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'loss': 2.0})
        tracker.record_step(1, {'loss': 4.0})

        smoothed = tracker.get_moving_average('loss', window=100)
        # Should average all available data
        assert smoothed[1][1] == 3.0

    def test_get_best_min(self):
        """Test finding minimum value."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'loss': 1.5})
        tracker.record_step(1, {'loss': 0.8})
        tracker.record_step(2, {'loss': 1.2})

        step, value = tracker.get_best('loss', mode='min')
        assert step == 1
        assert value == 0.8

    def test_get_best_max(self):
        """Test finding maximum value."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'accuracy': 0.6})
        tracker.record_step(1, {'accuracy': 0.9})
        tracker.record_step(2, {'accuracy': 0.7})

        step, value = tracker.get_best('accuracy', mode='max')
        assert step == 1
        assert value == 0.9

    def test_get_best_invalid_mode(self):
        """Test get_best with invalid mode."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'loss': 1.0})

        with pytest.raises(ValueError, match="Invalid mode"):
            tracker.get_best('loss', mode='invalid')

    def test_get_best_empty_metric(self):
        """Test get_best on empty metric."""
        tracker = TrainingMetricsTracker()

        with pytest.raises(ValueError, match="No data for metric"):
            tracker.get_best('loss')

    def test_improvement_rate_decreasing(self):
        """Test improvement rate for decreasing metric."""
        tracker = TrainingMetricsTracker()
        # Linear decrease: loss = 10 - step
        for i in range(20):
            tracker.record_step(i, {'loss': 10.0 - i})

        rate = tracker.get_improvement_rate('loss', window=20)
        assert rate < 0  # Decreasing
        assert abs(rate - (-1.0)) < 0.1  # Should be close to -1

    def test_improvement_rate_increasing(self):
        """Test improvement rate for increasing metric."""
        tracker = TrainingMetricsTracker()
        # Linear increase
        for i in range(20):
            tracker.record_step(i, {'accuracy': 0.5 + i * 0.01})

        rate = tracker.get_improvement_rate('accuracy', window=20)
        assert rate > 0  # Increasing

    def test_improvement_rate_insufficient_data(self):
        """Test improvement rate with insufficient data."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'loss': 1.0})

        rate = tracker.get_improvement_rate('loss')
        assert rate == 0.0

    def test_get_summary(self):
        """Test summary statistics."""
        tracker = TrainingMetricsTracker()
        tracker.record_step(0, {'loss': 2.0, 'accuracy': 0.5})
        tracker.record_step(1, {'loss': 1.0, 'accuracy': 0.7})
        tracker.record_step(2, {'loss': 1.5, 'accuracy': 0.9})

        summary = tracker.get_summary()
        assert 'loss' in summary
        assert 'accuracy' in summary
        assert summary['loss']['min'] == 1.0
        assert summary['loss']['max'] == 2.0
        assert summary['loss']['count'] == 3
        assert summary['accuracy']['latest'] == 0.9


class TestHaltingAnalyzer:
    """Tests for HaltingAnalyzer."""

    def test_record_and_retrieve_distribution(self):
        """Test recording halting steps and getting distribution."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        analyzer.record_halting([3, 5, 3, 7], [True, True, False, True])

        dist = analyzer.get_step_distribution()
        assert dist[3] == 2
        assert dist[5] == 1
        assert dist[7] == 1

    def test_accuracy_by_step(self):
        """Test accuracy breakdown by halting step."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        analyzer.record_halting([3, 3, 5, 5], [True, False, True, True])

        acc_by_step = analyzer.get_accuracy_by_step()
        assert acc_by_step[3] == 0.5  # 1/2 correct
        assert acc_by_step[5] == 1.0  # 2/2 correct

    def test_mean_steps(self):
        """Test mean halting steps calculation."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        analyzer.record_halting([2, 4, 6], [True, True, True])

        mean = analyzer.get_mean_steps()
        assert mean == 4.0

    def test_mean_steps_empty(self):
        """Test mean steps with no data."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        assert analyzer.get_mean_steps() == 0.0

    def test_early_halt_rate(self):
        """Test early halting rate calculation."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        # 3 samples halting at step 3, 2 at step 8
        analyzer.record_halting([3, 3, 3, 8, 8], [True, True, False, True, True])

        # Threshold at 50% = 5 steps
        early_rate = analyzer.get_early_halt_rate(threshold_ratio=0.5)
        assert early_rate == 0.6  # 3/5 samples

    def test_early_halt_rate_empty(self):
        """Test early halt rate with no data."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        assert analyzer.get_early_halt_rate() == 0.0

    def test_correlation_negative(self):
        """Test negative correlation (fewer steps -> more correct)."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        # Lower steps, higher accuracy
        analyzer.record_halting([2, 2, 8, 8], [True, True, False, False])

        corr = analyzer.get_correlation()
        assert corr < 0  # Negative correlation

    def test_correlation_positive(self):
        """Test positive correlation (more steps -> more correct)."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        # Higher steps, higher accuracy
        analyzer.record_halting([2, 2, 8, 8], [False, False, True, True])

        corr = analyzer.get_correlation()
        assert corr > 0  # Positive correlation

    def test_correlation_insufficient_data(self):
        """Test correlation with insufficient data."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        analyzer.record_halting([5], [True])

        corr = analyzer.get_correlation()
        assert corr == 0.0

    def test_record_mismatched_lengths(self):
        """Test recording with mismatched batch sizes."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)

        with pytest.raises(ValueError, match="must have same length"):
            analyzer.record_halting([1, 2, 3], [True, False])

    def test_get_summary(self):
        """Test comprehensive summary."""
        analyzer = HaltingAnalyzer(halt_max_steps=10)
        analyzer.record_halting([3, 5, 3, 7], [True, True, False, True])

        summary = analyzer.get_summary()
        assert summary['total_samples'] == 4
        assert summary['mean_steps'] > 0
        assert 'step_distribution' in summary
        assert 'accuracy_by_step' in summary


class TestConvergenceDetector:
    """Tests for ConvergenceDetector."""

    def test_initial_state(self):
        """Test initial state is 'training'."""
        detector = ConvergenceDetector()
        state = detector.update(1.0)
        assert state == 'training'
        assert not detector.is_converged()

    def test_improving_loss(self):
        """Test state remains 'training' with improving loss."""
        detector = ConvergenceDetector(patience=5, min_delta=0.01)
        for i in range(10):
            state = detector.update(1.0 - i * 0.1)
        assert state == 'training'

    def test_convergence_detection(self):
        """Test convergence when loss stops improving."""
        detector = ConvergenceDetector(patience=3, min_delta=0.01)
        detector.update(1.0)
        detector.update(0.5)  # Improvement
        # No more improvement for patience steps
        for _ in range(3):
            state = detector.update(0.5)
        assert state == 'converging'
        assert detector.is_converged()

    def test_divergence_detection(self):
        """Test divergence when loss increases significantly."""
        detector = ConvergenceDetector(divergence_threshold=2.0)
        detector.update(1.0)
        state = detector.update(3.0)  # 3x increase
        assert state == 'diverging'

    def test_plateau_detection(self):
        """Test plateau detection."""
        detector = ConvergenceDetector(min_delta=0.001)
        detector.update(1.0)
        # Small fluctuations around 1.0
        for _ in range(5):
            detector.update(1.0001)
        state = detector.update(1.0)
        # Should eventually detect plateau
        assert detector.get_plateau_count() > 0

    def test_get_best_value(self):
        """Test tracking best value."""
        detector = ConvergenceDetector()
        detector.update(2.0)
        detector.update(1.0)
        detector.update(1.5)

        assert detector.get_best_value() == 1.0

    def test_get_best_value_empty(self):
        """Test best value before any updates."""
        detector = ConvergenceDetector()
        assert detector.get_best_value() == float('inf')

    def test_get_summary(self):
        """Test summary information."""
        detector = ConvergenceDetector(patience=3)
        detector.update(1.0)
        detector.update(0.5)
        detector.update(0.5)

        summary = detector.get_summary()
        assert summary['state'] in ['training', 'converging', 'diverging', 'plateau']
        assert summary['best_value'] == 0.5
        assert summary['total_steps'] == 3


class TestModelProfiler:
    """Tests for ModelProfiler."""

    def test_parameter_counting(self):
        """Test parameter counting for small model."""
        profiler = ModelProfiler(
            hidden_size=128,
            num_heads=4,
            h_layers=2,
            l_layers=2,
            h_cycles=3,
            l_cycles=2,
            vocab_size=1000,
            seq_len=64,
        )

        params = profiler.count_parameters()
        assert params['total'] > 0
        assert params['embedding'] == 1000 * 128
        assert params['lm_head'] == 128 * 1000
        assert params['q_head'] == 128 * 2
        assert params['h_level'] > 0
        assert params['l_level'] > 0

    def test_parameter_counts_scale_with_layers(self):
        """Test parameter counts scale with number of layers."""
        profiler1 = ModelProfiler(128, 4, 2, 2, 3, 2, 1000, 64)
        profiler2 = ModelProfiler(128, 4, 4, 4, 3, 2, 1000, 64)

        params1 = profiler1.count_parameters()
        params2 = profiler2.count_parameters()

        # Double layers should increase total params
        assert params2['h_level'] > params1['h_level']
        assert params2['l_level'] > params1['l_level']
        assert params2['total'] > params1['total']

    def test_flops_estimation(self):
        """Test FLOP estimation."""
        profiler = ModelProfiler(128, 4, 2, 2, 3, 2, 1000, 64)

        flops = profiler.estimate_flops_per_step()
        assert flops['attention_per_layer'] > 0
        assert flops['mlp_per_layer'] > 0
        assert flops['h_level'] > 0
        assert flops['l_level'] > 0
        assert flops['total'] > 0

    def test_flops_per_iteration(self):
        """Test total FLOPs including cycles."""
        profiler = ModelProfiler(128, 4, 2, 2, h_cycles=3, l_cycles=2, vocab_size=1000, seq_len=64)

        total_flops = profiler.estimate_flops_per_iteration()
        step_flops = profiler.estimate_flops_per_step()['total']

        # Should be step_flops * (h_cycles * (1 + l_cycles))
        # 3 * (1 + 2) = 9 iterations
        expected_iterations = 3 * (1 + 2)
        assert total_flops == step_flops * expected_iterations

    def test_memory_estimation(self):
        """Test memory estimation."""
        profiler = ModelProfiler(128, 4, 2, 2, 3, 2, 1000, 64)

        memory = profiler.estimate_memory_bytes(batch_size=8, dtype_bytes=2)
        assert memory['parameters'] > 0
        assert memory['activations'] > 0
        assert memory['total'] == memory['parameters'] + memory['activations']

    def test_memory_scales_with_batch_size(self):
        """Test memory scales with batch size."""
        profiler = ModelProfiler(128, 4, 2, 2, 3, 2, 1000, 64)

        mem1 = profiler.estimate_memory_bytes(batch_size=1)
        mem2 = profiler.estimate_memory_bytes(batch_size=4)

        # Activations should scale, parameters stay same
        assert mem2['parameters'] == mem1['parameters']
        assert mem2['activations'] > mem1['activations']

    def test_get_summary(self):
        """Test comprehensive summary."""
        profiler = ModelProfiler(128, 4, 2, 2, 3, 2, 1000, 64)

        summary = profiler.get_summary()
        assert 'parameters' in summary
        assert 'flops_per_step' in summary
        assert 'flops_per_iteration' in summary
        assert 'memory_bytes' in summary
        assert 'config' in summary
        assert summary['config']['hidden_size'] == 128


class TestExperimentComparer:
    """Tests for ExperimentComparer."""

    def test_add_and_compare_single_run(self):
        """Test adding and comparing a single run."""
        comparer = ExperimentComparer()
        metrics = {
            'loss': [(0, 2.0), (1, 1.5), (2, 1.0)],
        }
        comparer.add_run('run1', metrics)

        comparison = comparer.compare_metric('loss')
        assert 'run1' in comparison
        assert comparison['run1']['best'] == 1.0
        assert comparison['run1']['final'] == 1.0

    def test_compare_multiple_runs(self):
        """Test comparing multiple runs."""
        comparer = ExperimentComparer()

        run1_metrics = {'loss': [(0, 2.0), (1, 1.0), (2, 0.8)]}
        run2_metrics = {'loss': [(0, 2.0), (1, 1.5), (2, 1.2)]}

        comparer.add_run('run1', run1_metrics)
        comparer.add_run('run2', run2_metrics)

        comparison = comparer.compare_metric('loss')
        assert comparison['run1']['best'] < comparison['run2']['best']

    def test_rank_runs_min(self):
        """Test ranking runs by minimum value."""
        comparer = ExperimentComparer()

        comparer.add_run('run1', {'loss': [(0, 1.0), (1, 0.5)]})
        comparer.add_run('run2', {'loss': [(0, 2.0), (1, 1.5)]})
        comparer.add_run('run3', {'loss': [(0, 1.5), (1, 0.3)]})

        ranked = comparer.rank_runs('loss', mode='min')
        assert len(ranked) == 3
        assert ranked[0][0] == 'run3'  # Best is 0.3
        assert ranked[1][0] == 'run1'  # Best is 0.5
        assert ranked[2][0] == 'run2'  # Best is 1.5

    def test_rank_runs_max(self):
        """Test ranking runs by maximum value."""
        comparer = ExperimentComparer()

        comparer.add_run('run1', {'accuracy': [(0, 0.5), (1, 0.7)]})
        comparer.add_run('run2', {'accuracy': [(0, 0.6), (1, 0.9)]})

        ranked = comparer.rank_runs('accuracy', mode='max')
        assert ranked[0][0] == 'run2'  # Best is 0.9

    def test_missing_metric(self):
        """Test handling runs missing a metric."""
        comparer = ExperimentComparer()

        comparer.add_run('run1', {'loss': [(0, 1.0)]})
        comparer.add_run('run2', {'accuracy': [(0, 0.8)]})

        comparison = comparer.compare_metric('loss')
        assert 'run1' in comparison
        assert 'run2' not in comparison

    def test_get_summary(self):
        """Test summary generation."""
        comparer = ExperimentComparer()

        comparer.add_run('run1', {'loss': [(0, 1.0)], 'accuracy': [(0, 0.5)]})
        comparer.add_run('run2', {'loss': [(0, 2.0)]})

        summary = comparer.get_summary()
        assert summary['num_runs'] == 2
        assert set(summary['run_names']) == {'run1', 'run2'}
        assert 'loss' in summary['metrics']
        assert 'accuracy' in summary['metrics']

    def test_empty_comparer(self):
        """Test operations on empty comparer."""
        comparer = ExperimentComparer()

        assert comparer.compare_metric('loss') == {}
        assert comparer.rank_runs('loss') == []
        assert comparer.get_summary() == {}

    def test_convergence_step_detection(self):
        """Test convergence step detection in comparison."""
        comparer = ExperimentComparer()

        # Run that converges early
        converged = [(i, 1.0 if i < 5 else 0.5) for i in range(20)]
        comparer.add_run('converged', {'loss': converged})

        comparison = comparer.compare_metric('loss')
        assert comparison['converged']['convergence_step'] is not None
