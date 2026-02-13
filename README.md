# hrm-enhanced

Enhanced version of [HRM (Hierarchical Reasoning Model)](https://github.com/sapientinc/HRM) — a hierarchical reasoning architecture that uses two-level iterative transformer reasoning with Adaptive Computation Time (ACT) and Q-learning based halting to solve puzzles like mazes, sudoku, and ARC.

This project adds **2,108 lines** of pure-Python analytics, puzzle generation, and algorithmic utilities on top of the original codebase, with **147 tests** — all runnable without GPU.

## What's New

### Module 1: Analytics & Profiling (`hrm_enhanced/analytics.py`)

Training monitoring and model analysis tools:

| Class | Purpose |
|-------|---------|
| `TrainingMetricsTracker` | Track loss/accuracy over time with moving averages and improvement rates |
| `HaltingAnalyzer` | Analyze ACT halting patterns, accuracy-by-step, correlation analysis |
| `ConvergenceDetector` | Detect convergence, divergence, or plateau in training |
| `ModelProfiler` | Estimate parameter counts, FLOPs, memory usage (pure math) |
| `ExperimentComparer` | Compare and rank multiple training runs |

```python
from hrm_enhanced import HaltingAnalyzer, ModelProfiler

# Analyze ACT halting behavior
analyzer = HaltingAnalyzer(halt_max_steps=8)
analyzer.record_halting(batch_steps=[3, 5, 8, 2], batch_correct=[True, True, False, True])
print(analyzer.get_accuracy_by_step())
# {2: 1.0, 3: 1.0, 5: 1.0, 8: 0.0}  — early halting correlates with correctness

# Profile model complexity
profiler = ModelProfiler(
    hidden_size=512, num_heads=8, h_layers=4, l_layers=4,
    h_cycles=3, l_cycles=3, vocab_size=16, seq_len=900
)
print(f"Parameters: {profiler.count_parameters()['total']:,}")
print(f"FLOPs/iteration: {profiler.estimate_flops_per_iteration():,}")
```

### Module 2: Puzzle Generation & Validation (`hrm_enhanced/puzzles.py`)

Programmatic puzzle generation matching HRM's training data format:

| Class | Purpose |
|-------|---------|
| `MazeGenerator` | Generate mazes via DFS or Prim's algorithm, solve with BFS |
| `SudokuGenerator` | Generate and solve 4x4 or 9x9 sudoku puzzles |
| `GridTransformer` | All 8 dihedral transforms (matching original HRM augmentation) |
| `PuzzleDifficultyEstimator` | Estimate difficulty of mazes, sudoku, or generic grids |
| `PuzzleValidator` | Validate maze paths, sudoku solutions, grid transforms |

```python
from hrm_enhanced import MazeGenerator, GridTransformer

# Generate and solve a maze
mg = MazeGenerator(15, 15, seed=42)
grid, start, goal = mg.generate_dfs()
path = mg.solve_bfs(grid, start, goal)
tokens = mg.to_token_grid(grid, start, goal, path)

# Apply dihedral symmetry (same as HRM's data augmentation)
gt = GridTransformer(tokens)
all_augmented = gt.all_transforms()  # 8 symmetric variants
restored = GridTransformer(all_augmented[3]).inverse_dihedral(3)
assert restored == tokens  # round-trip
```

### Module 3: Advanced Algorithms (`hrm_enhanced/algorithms.py`)

Algorithmic building blocks for hierarchical reasoning:

| Class | Purpose |
|-------|---------|
| `AdaptiveComputationController` | ACT strategies: Q-learning, entropy, confidence, fixed |
| `HierarchicalScheduler` | LR scheduling with level-specific multipliers (cosine/linear/step/poly) |
| `GradientAnalyzer` | Detect vanishing/exploding gradients per hierarchy level |
| `StableMaxComputer` | Pure Python StableMax activation (novel alternative to softmax) |
| `EnsemblePredictor` | Aggregate predictions across reasoning steps |
| `CurriculumScheduler` | Schedule puzzle difficulty during training |

```python
from hrm_enhanced import StableMaxComputer, AdaptiveComputationController

# StableMax: numerically stable alternative to softmax
logits = [2.0, -1.0, 0.5, -3.0]
probs = StableMaxComputer.stablemax(logits)
print(f"Sum: {sum(probs):.4f}")  # 1.0000
comparison = StableMaxComputer.compare_with_softmax(logits)

# Adaptive computation: decide when to stop reasoning
act = AdaptiveComputationController(max_steps=8, strategy='confidence')
should_stop = act.should_halt(step=3, q_halt=0.8, q_continue=0.3, confidence=0.95)
```

## Project Structure

```
hrm-enhanced/
├── models/                    # Original HRM (untouched)
│   ├── hrm/
│   │   └── hrm_act_v1.py     # Hierarchical model with ACT + Q-learning
│   ├── layers.py              # Attention, SwiGLU, RoPE, RMS norm
│   ├── losses.py              # StableMax CE, ACT loss head
│   ├── common.py              # Truncated normal init
│   └── sparse_embedding.py    # Sparse embedding + SignSGD optimizer
├── pretrain.py                # Training loop with distributed support
├── evaluate.py                # Evaluation script
├── puzzle_dataset.py          # Dataset loading for puzzles
├── dataset/                   # Dataset builders (maze, sudoku, ARC)
├── hrm_enhanced/              # New enhancement package
│   ├── __init__.py
│   ├── analytics.py           # 732 lines — training profiling & metrics
│   ├── puzzles.py             # 752 lines — puzzle generation & validation
│   └── algorithms.py          # 624 lines — ACT, scheduling, StableMax
├── tests/
│   ├── test_analytics.py      # 47 tests
│   ├── test_puzzles.py        # 57 tests
│   └── test_algorithms.py     # 43 tests
└── requirements.txt
```

## Testing

All 147 tests run with pure Python — no GPU required:

```bash
pip install pytest
python -m pytest tests/ -v
```

## Original Project

- **Repository**: [sapientinc/HRM](https://github.com/sapientinc/HRM)
- **Stars**: 12.3k+
- **License**: Apache-2.0
- **Description**: Hierarchical Reasoning Model — a two-level iterative transformer architecture with Adaptive Computation Time for solving visual reasoning puzzles (mazes, sudoku, ARC).

## License

Apache-2.0 — same as the original project.
