"""
HRM Enhanced - Analytics, puzzle generators, and algorithms for Hierarchical Reasoning Models.

This package provides inference analytics, puzzle generation/validation,
and advanced algorithmic utilities for HRM, all testable without GPU.
"""

from .analytics import (
    TrainingMetricsTracker,
    HaltingAnalyzer,
    ConvergenceDetector,
    ModelProfiler,
    ExperimentComparer,
)

from .puzzles import (
    MazeGenerator,
    SudokuGenerator,
    GridTransformer,
    PuzzleDifficultyEstimator,
    PuzzleValidator,
)

from .algorithms import (
    AdaptiveComputationController,
    HierarchicalScheduler,
    GradientAnalyzer,
    StableMaxComputer,
    EnsemblePredictor,
    CurriculumScheduler,
)

__version__ = "0.1.0"

__all__ = [
    # Analytics
    "TrainingMetricsTracker",
    "HaltingAnalyzer",
    "ConvergenceDetector",
    "ModelProfiler",
    "ExperimentComparer",
    # Puzzles
    "MazeGenerator",
    "SudokuGenerator",
    "GridTransformer",
    "PuzzleDifficultyEstimator",
    "PuzzleValidator",
    # Algorithms
    "AdaptiveComputationController",
    "HierarchicalScheduler",
    "GradientAnalyzer",
    "StableMaxComputer",
    "EnsemblePredictor",
    "CurriculumScheduler",
]
