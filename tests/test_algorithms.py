"""
Tests for hrm_enhanced.algorithms module.

Comprehensive tests for ACT controllers, LR schedulers, gradient analyzers,
stablemax activation, ensemble predictors, and curriculum schedulers.
"""

import math
import pytest
from hrm_enhanced.algorithms import (
    AdaptiveComputationController,
    HierarchicalScheduler,
    GradientAnalyzer,
    StableMaxComputer,
    EnsemblePredictor,
    CurriculumScheduler
)


# AdaptiveComputationController Tests

def test_act_controller_q_learning_halt():
    """Test Q-learning strategy halts when q_halt > q_continue."""
    controller = AdaptiveComputationController(max_steps=10, strategy='q_learning')
    assert controller.should_halt(step=3, q_halt=0.8, q_continue=0.5) is True
    assert controller.should_halt(step=3, q_halt=0.3, q_continue=0.7) is False


def test_act_controller_max_steps():
    """Test controller always halts at max steps."""
    controller = AdaptiveComputationController(max_steps=5, strategy='q_learning')
    assert controller.should_halt(step=4, q_halt=0.0, q_continue=1.0) is True
    assert controller.should_halt(step=5, q_halt=0.0, q_continue=1.0) is True


def test_act_controller_entropy_strategy():
    """Test entropy-based halting."""
    controller = AdaptiveComputationController(max_steps=10, strategy='entropy')
    assert controller.should_halt(step=2, q_halt=0.0, q_continue=0.0, entropy=0.3) is True
    assert controller.should_halt(step=2, q_halt=0.0, q_continue=0.0, entropy=0.8) is False


def test_act_controller_confidence_strategy():
    """Test confidence-based halting."""
    controller = AdaptiveComputationController(max_steps=10, strategy='confidence')
    assert controller.should_halt(step=2, q_halt=0.0, q_continue=0.0, confidence=0.9) is True
    assert controller.should_halt(step=2, q_halt=0.0, q_continue=0.0, confidence=0.5) is False


def test_act_controller_fixed_strategy():
    """Test fixed-step halting."""
    controller = AdaptiveComputationController(max_steps=10, strategy='fixed')
    assert controller.should_halt(step=4, q_halt=0.0, q_continue=0.0) is False
    assert controller.should_halt(step=5, q_halt=0.0, q_continue=0.0) is True


def test_act_controller_stats():
    """Test statistics tracking."""
    controller = AdaptiveComputationController(max_steps=10, strategy='q_learning')
    controller.should_halt(step=2, q_halt=0.8, q_continue=0.5)
    controller.should_halt(step=3, q_halt=0.3, q_continue=0.7)
    controller.should_halt(step=5, q_halt=0.9, q_continue=0.4)

    stats = controller.get_stats()
    assert stats['total_calls'] == 3
    assert stats['total_halts'] == 2
    assert stats['total_steps'] == 9  # 3 + 6
    assert stats['avg_step'] == 4.5


def test_act_controller_exploration():
    """Test exploration action generation."""
    controller = AdaptiveComputationController(max_steps=10, strategy='q_learning')
    min_steps = controller.get_exploration_action(step=0, exploration_prob=1.0, seed=42)
    assert 0 <= min_steps < 10


def test_act_controller_target_q():
    """Test Q-value target computation."""
    controller = AdaptiveComputationController(max_steps=10, strategy='q_learning')
    target = controller.compute_target_q(reward=1.0, next_q_halt=0.5, next_q_continue=0.8, discount=0.99)
    expected = 1.0 + 0.99 * 0.8
    assert abs(target - expected) < 1e-6


# HierarchicalScheduler Tests

def test_scheduler_warmup():
    """Test warmup phase increases LR linearly."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=100, total_steps=1000, strategy='cosine')
    lr_0 = scheduler.get_lr(0)
    lr_50 = scheduler.get_lr(50)
    lr_99 = scheduler.get_lr(99)

    assert lr_0 < lr_50 < lr_99
    assert abs(lr_99 - 0.001) < 1e-6


def test_scheduler_cosine():
    """Test cosine decay after warmup."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=10, total_steps=100, strategy='cosine')
    lr_10 = scheduler.get_lr(10)
    lr_55 = scheduler.get_lr(55)
    lr_99 = scheduler.get_lr(99)

    assert lr_10 > lr_55 > lr_99


def test_scheduler_linear():
    """Test linear decay."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=10, total_steps=100, strategy='linear')
    lr_10 = scheduler.get_lr(10)
    lr_55 = scheduler.get_lr(55)
    lr_99 = scheduler.get_lr(99)

    assert lr_10 > lr_55 > lr_99


def test_scheduler_step():
    """Test step decay."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=10, total_steps=100, strategy='step')
    lr_10 = scheduler.get_lr(10)
    lr_60 = scheduler.get_lr(60)
    lr_80 = scheduler.get_lr(80)

    assert lr_10 > lr_60 > lr_80


def test_scheduler_polynomial():
    """Test polynomial decay."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=10, total_steps=100, strategy='polynomial')
    lr_10 = scheduler.get_lr(10)
    lr_55 = scheduler.get_lr(55)

    assert lr_10 > lr_55


def test_scheduler_level_multipliers():
    """Test level-specific LR multipliers."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=10, total_steps=100, strategy='cosine')
    base_lr = scheduler.get_lr(50)
    h_lr = scheduler.get_lr_for_level(50, 'h_level')
    embedding_lr = scheduler.get_lr_for_level(50, 'embedding')

    assert abs(h_lr - base_lr) < 1e-9
    assert abs(embedding_lr - base_lr * 0.1) < 1e-9


def test_scheduler_custom_multiplier():
    """Test setting custom multipliers."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=10, total_steps=100, strategy='cosine')
    scheduler.set_level_multiplier('custom_level', 0.5)
    base_lr = scheduler.get_lr(50)
    custom_lr = scheduler.get_lr_for_level(50, 'custom_level')

    assert abs(custom_lr - base_lr * 0.5) < 1e-9


def test_scheduler_warmup_fraction():
    """Test warmup fraction computation."""
    scheduler = HierarchicalScheduler(base_lr=0.001, warmup_steps=100, total_steps=1000, strategy='cosine')
    assert abs(scheduler.warmup_fraction(0) - 0.01) < 1e-6
    assert abs(scheduler.warmup_fraction(49) - 0.5) < 1e-6
    assert abs(scheduler.warmup_fraction(99) - 1.0) < 1e-6
    assert scheduler.warmup_fraction(100) == 1.0


# GradientAnalyzer Tests

def test_gradient_analyzer_record():
    """Test gradient recording."""
    analyzer = GradientAnalyzer(h_layers=3, l_layers=4)
    analyzer.record_gradients('h_level_0', grad_norm=0.5, grad_mean=0.1, grad_std=0.2)
    analyzer.record_gradients('h_level_0', grad_norm=0.6, grad_mean=0.12, grad_std=0.22)

    assert len(analyzer.gradients['h_level_0']) == 2


def test_gradient_analyzer_detect_vanishing():
    """Test vanishing gradient detection."""
    analyzer = GradientAnalyzer(h_layers=3, l_layers=4)
    analyzer.record_gradients('h_level_0', grad_norm=1e-8, grad_mean=0.0, grad_std=0.0)
    analyzer.record_gradients('l_level_0', grad_norm=0.5, grad_mean=0.1, grad_std=0.2)

    vanishing = analyzer.detect_vanishing(threshold=1e-7)
    assert 'h_level_0' in vanishing
    assert 'l_level_0' not in vanishing


def test_gradient_analyzer_detect_exploding():
    """Test exploding gradient detection."""
    analyzer = GradientAnalyzer(h_layers=3, l_layers=4)
    analyzer.record_gradients('h_level_0', grad_norm=150.0, grad_mean=50.0, grad_std=20.0)
    analyzer.record_gradients('l_level_0', grad_norm=0.5, grad_mean=0.1, grad_std=0.2)

    exploding = analyzer.detect_exploding(threshold=100.0)
    assert 'h_level_0' in exploding
    assert 'l_level_0' not in exploding


def test_gradient_analyzer_flow_summary():
    """Test gradient flow summary."""
    analyzer = GradientAnalyzer(h_layers=2, l_layers=2)
    analyzer.record_gradients('h_level_0', grad_norm=0.5, grad_mean=0.1, grad_std=0.2)
    analyzer.record_gradients('h_level_1', grad_norm=0.6, grad_mean=0.12, grad_std=0.22)
    analyzer.record_gradients('l_level_0', grad_norm=0.4, grad_mean=0.08, grad_std=0.18)
    analyzer.record_gradients('embedding', grad_norm=0.3, grad_mean=0.05, grad_std=0.15)

    summary = analyzer.get_flow_summary()
    assert summary['h_level']['count'] == 2
    assert summary['l_level']['count'] == 1
    assert summary['other']['count'] == 1


def test_gradient_analyzer_health_report():
    """Test gradient health classification."""
    analyzer = GradientAnalyzer(h_layers=2, l_layers=2)
    analyzer.record_gradients('h_level_0', grad_norm=0.01, grad_mean=0.001, grad_std=0.002)
    analyzer.record_gradients('l_level_0', grad_norm=0.02, grad_mean=0.002, grad_std=0.003)
    analyzer.record_gradients('embedding', grad_norm=0.015, grad_mean=0.0015, grad_std=0.0025)

    health = analyzer.get_health_report()
    assert health['h_level'] in ['healthy', 'warning', 'critical']
    assert health['l_level'] in ['healthy', 'warning', 'critical']


# StableMaxComputer Tests

def test_stablemax_s_function():
    """Test s(x) function properties."""
    assert StableMaxComputer.s(0.0) == 1.0
    assert StableMaxComputer.s(1.0) == 2.0
    assert abs(StableMaxComputer.s(-0.5) - 2.0/3.0) < 1e-9  # 1/(1-(-0.5)) = 1/1.5 = 2/3

    # Monotonic
    assert StableMaxComputer.s(-1.0) < StableMaxComputer.s(0.0) < StableMaxComputer.s(1.0)


def test_stablemax_probabilities_sum_to_one():
    """Test stablemax output sums to 1."""
    logits = [1.0, 2.0, 3.0, 0.5]
    probs = StableMaxComputer.stablemax(logits)
    assert abs(sum(probs) - 1.0) < 1e-9


def test_stablemax_all_positive():
    """Test stablemax outputs are all positive."""
    logits = [-10.0, 0.0, 5.0]
    probs = StableMaxComputer.stablemax(logits)
    assert all(p > 0 for p in probs)


def test_stablemax_argmax_preserved():
    """Test stablemax preserves argmax."""
    logits = [1.0, 5.0, 2.0]
    probs = StableMaxComputer.stablemax(logits)
    assert probs.index(max(probs)) == 1


def test_stablemax_log_probabilities():
    """Test log stablemax."""
    logits = [1.0, 2.0, 3.0]
    log_probs = StableMaxComputer.log_stablemax(logits)
    probs = StableMaxComputer.stablemax(logits)

    for lp, p in zip(log_probs, probs):
        assert abs(lp - math.log(p)) < 1e-9


def test_stablemax_cross_entropy():
    """Test cross entropy is positive."""
    logits = [1.0, 2.0, 3.0]
    loss = StableMaxComputer.cross_entropy(logits, target_index=2)
    assert loss > 0


def test_stablemax_cross_entropy_correct_class():
    """Test cross entropy is smaller for correct class."""
    logits = [1.0, 5.0, 2.0]
    loss_correct = StableMaxComputer.cross_entropy(logits, target_index=1)
    loss_wrong = StableMaxComputer.cross_entropy(logits, target_index=0)
    assert loss_correct < loss_wrong


def test_stablemax_vs_softmax():
    """Test comparison with softmax."""
    logits = [1.0, 2.0, 3.0]
    comparison = StableMaxComputer.compare_with_softmax(logits)

    assert 'stablemax' in comparison
    assert 'softmax' in comparison
    assert comparison['max_abs_diff'] >= 0
    assert comparison['kl_divergence'] >= 0


# EnsemblePredictor Tests

def test_ensemble_last_strategy():
    """Test 'last' aggregation uses only final prediction."""
    ensemble = EnsemblePredictor(aggregation='last')
    ensemble.add_prediction(0, [1, 2, 3], confidence=0.5)
    ensemble.add_prediction(1, [4, 5, 6], confidence=0.8)

    result = ensemble.predict()
    assert result == [4, 5, 6]


def test_ensemble_best_confidence_strategy():
    """Test 'best_confidence' selects highest confidence."""
    ensemble = EnsemblePredictor(aggregation='best_confidence')
    ensemble.add_prediction(0, [1, 2, 3], confidence=0.9)
    ensemble.add_prediction(1, [4, 5, 6], confidence=0.5)

    result = ensemble.predict()
    assert result == [1, 2, 3]


def test_ensemble_majority_vote():
    """Test majority vote aggregation."""
    ensemble = EnsemblePredictor(aggregation='majority_vote')
    ensemble.add_prediction(0, [1, 2, 3], confidence=0.5)
    ensemble.add_prediction(1, [1, 2, 4], confidence=0.5)
    ensemble.add_prediction(2, [1, 3, 3], confidence=0.5)

    result = ensemble.predict()
    assert result[0] == 1  # All agree on position 0
    assert result[1] == 2  # Majority for position 1


def test_ensemble_weighted_average():
    """Test weighted average by confidence."""
    ensemble = EnsemblePredictor(aggregation='weighted_average')
    ensemble.add_prediction(0, [1, 2], confidence=0.9)
    ensemble.add_prediction(1, [2, 2], confidence=0.1)

    result = ensemble.predict()
    assert result[0] == 1  # Higher weight on first prediction


def test_ensemble_agreement_score():
    """Test agreement score calculation."""
    ensemble = EnsemblePredictor(aggregation='majority_vote')
    ensemble.add_prediction(0, [1, 2, 3], confidence=0.5)
    ensemble.add_prediction(1, [1, 2, 4], confidence=0.5)
    ensemble.add_prediction(2, [1, 3, 3], confidence=0.5)

    score = ensemble.get_agreement_score()
    assert abs(score - 1/3) < 1e-6  # Only position 0 agrees


def test_ensemble_step_weights():
    """Test step weight calculation."""
    ensemble = EnsemblePredictor(aggregation='weighted_average')
    ensemble.add_prediction(0, [1], confidence=0.6)
    ensemble.add_prediction(1, [2], confidence=0.4)

    weights = ensemble.get_step_weights()
    assert abs(weights[0] - 0.6) < 1e-6
    assert abs(weights[1] - 0.4) < 1e-6


def test_ensemble_reset():
    """Test reset clears predictions."""
    ensemble = EnsemblePredictor(aggregation='majority_vote')
    ensemble.add_prediction(0, [1, 2], confidence=0.5)
    ensemble.reset()

    assert ensemble.predict() == []


# CurriculumScheduler Tests

def test_curriculum_linear():
    """Test linear difficulty progression."""
    scheduler = CurriculumScheduler(total_steps=100, strategy='linear')
    assert abs(scheduler.get_difficulty(0) - 0.0) < 1e-6
    assert abs(scheduler.get_difficulty(50) - 0.5) < 1e-6
    assert abs(scheduler.get_difficulty(100) - 1.0) < 1e-6


def test_curriculum_step():
    """Test step difficulty progression."""
    scheduler = CurriculumScheduler(total_steps=100, strategy='step')
    assert abs(scheduler.get_difficulty(20) - 0.33) < 1e-6
    assert abs(scheduler.get_difficulty(50) - 0.66) < 1e-6
    assert abs(scheduler.get_difficulty(80) - 1.0) < 1e-6


def test_curriculum_exponential():
    """Test exponential difficulty progression."""
    scheduler = CurriculumScheduler(total_steps=100, strategy='exponential')
    diff_0 = scheduler.get_difficulty(0)
    diff_50 = scheduler.get_difficulty(50)
    diff_100 = scheduler.get_difficulty(100)

    assert diff_0 < diff_50 < diff_100


def test_curriculum_self_paced():
    """Test self-paced difficulty adjustment."""
    scheduler = CurriculumScheduler(total_steps=100, strategy='self_paced')
    scheduler.update_performance(0.9)  # High accuracy
    diff_high = scheduler.get_difficulty(50)

    scheduler.update_performance(0.5)  # Low accuracy
    diff_low = scheduler.get_difficulty(50)

    assert diff_high > diff_low


def test_curriculum_filter_puzzles():
    """Test puzzle filtering by difficulty."""
    scheduler = CurriculumScheduler(total_steps=100, strategy='linear')
    puzzle_diffs = [0.1, 0.3, 0.5, 0.7, 0.9]

    # At step 50, target difficulty is 0.5, should include [0.3, 0.5, 0.7]
    indices = scheduler.filter_puzzles(50, puzzle_diffs)
    assert 2 in indices  # 0.5


def test_curriculum_filter_ensures_one():
    """Test filter always returns at least one puzzle."""
    scheduler = CurriculumScheduler(total_steps=100, strategy='linear')
    puzzle_diffs = [0.9, 0.95, 1.0]

    # At step 0, target is 0.0, but should still return closest
    indices = scheduler.filter_puzzles(0, puzzle_diffs)
    assert len(indices) >= 1


def test_curriculum_summary():
    """Test curriculum summary."""
    scheduler = CurriculumScheduler(total_steps=100, strategy='linear')
    scheduler.update_performance(0.85)

    summary = scheduler.get_summary()
    assert summary['strategy'] == 'linear'
    assert summary['total_steps'] == 100
    assert summary['current_accuracy'] == 0.85
