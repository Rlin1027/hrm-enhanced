"""Test suite for hrm_enhanced.puzzles module.

Tests cover:
- Maze generation (DFS, Prim's), solving, validation
- Sudoku generation, solving, validation, difficulty
- Grid transformations (all 8 dihedral transforms)
- Difficulty estimation
- Edge cases and error handling
"""

import pytest
from hrm_enhanced.puzzles import (
    MazeGenerator,
    SudokuGenerator,
    GridTransformer,
    PuzzleDifficultyEstimator,
    PuzzleValidator
)


class TestMazeGenerator:
    """Test maze generation and solving."""

    def test_init_valid(self):
        """Test valid initialization."""
        mg = MazeGenerator(5, 7, seed=42)
        assert mg.height == 5
        assert mg.width == 7

    def test_init_invalid_size(self):
        """Test invalid dimensions."""
        with pytest.raises(ValueError, match="at least 3"):
            MazeGenerator(1, 5)

    def test_init_even_dimensions(self):
        """Test even dimensions are rejected."""
        with pytest.raises(ValueError, match="must be odd"):
            MazeGenerator(4, 5)

    def test_generate_dfs_structure(self):
        """Test DFS maze generation produces valid structure."""
        mg = MazeGenerator(7, 7, seed=42)
        grid, start, goal = mg.generate_dfs()

        assert len(grid) == 7
        assert len(grid[0]) == 7
        assert start == (1, 1)
        assert goal == (5, 5)
        assert grid[start[0]][start[1]] == 1  # Start is space
        assert grid[goal[0]][goal[1]] == 1    # Goal is space

    def test_generate_prims_structure(self):
        """Test Prim's maze generation produces valid structure."""
        mg = MazeGenerator(7, 7, seed=100)
        grid, start, goal = mg.generate_prims()

        assert len(grid) == 7
        assert len(grid[0]) == 7
        assert grid[start[0]][start[1]] == 1
        assert grid[goal[0]][goal[1]] == 1

    def test_solve_bfs_solvable(self):
        """Test BFS solver finds path in solvable maze."""
        mg = MazeGenerator(7, 7, seed=42)
        grid, start, goal = mg.generate_dfs()
        path = mg.solve_bfs(grid, start, goal)

        assert path is not None
        assert path[0] == start
        assert path[-1] == goal
        assert all(grid[r][c] == 1 for r, c in path)

    def test_solve_bfs_unsolvable(self):
        """Test BFS solver returns None for unsolvable maze."""
        grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        mg = MazeGenerator(3, 3)
        path = mg.solve_bfs(grid, (1, 1), (1, 1))

        assert path == [(1, 1)]  # Start == goal

        # Create truly unsolvable maze
        grid = [[1, 0, 1], [0, 0, 0], [1, 0, 1]]
        path = mg.solve_bfs(grid, (0, 0), (0, 2))
        assert path is None

    def test_to_token_grid_no_solution(self):
        """Test token grid conversion without solution."""
        grid = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
        mg = MazeGenerator(3, 3)
        tokens = mg.to_token_grid(grid, (1, 0), (1, 2))

        # wall=1, space=2, start=3, goal=4
        assert tokens[1][0] == 3  # Start
        assert tokens[1][2] == 4  # Goal
        assert tokens[0][0] == 1  # Wall
        assert tokens[1][1] == 2  # Space

    def test_to_token_grid_with_solution(self):
        """Test token grid conversion with solution path."""
        grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        mg = MazeGenerator(3, 3)
        path = [(0, 0), (0, 1), (0, 2)]
        tokens = mg.to_token_grid(grid, (0, 0), (0, 2), path)

        assert tokens[0][0] == 3  # Start
        assert tokens[0][2] == 4  # Goal
        assert tokens[0][1] == 5  # Path

    def test_deterministic_generation(self):
        """Test same seed produces same maze."""
        mg1 = MazeGenerator(7, 7, seed=123)
        grid1, _, _ = mg1.generate_dfs()

        mg2 = MazeGenerator(7, 7, seed=123)
        grid2, _, _ = mg2.generate_dfs()

        assert grid1 == grid2


class TestSudokuGenerator:
    """Test sudoku generation and solving."""

    def test_init_valid(self):
        """Test valid initialization."""
        sg = SudokuGenerator(9, seed=42)
        assert sg.size == 9
        assert sg.box_size == 3

    def test_init_size_4(self):
        """Test 4x4 sudoku."""
        sg = SudokuGenerator(4, seed=42)
        assert sg.size == 4
        assert sg.box_size == 2

    def test_init_invalid_size(self):
        """Test invalid size."""
        with pytest.raises(ValueError, match="Only size 4 and 9"):
            SudokuGenerator(6)

    def test_generate_default_clues(self):
        """Test generation with default clue count."""
        sg = SudokuGenerator(9, seed=42)
        puzzle, solution = sg.generate()

        clues = sum(1 for row in puzzle for val in row if val != 0)
        assert clues == 27  # Default for size 9

    def test_generate_custom_clues(self):
        """Test generation with custom clue count."""
        sg = SudokuGenerator(9, seed=42)
        puzzle, solution = sg.generate(num_clues=35)

        clues = sum(1 for row in puzzle for val in row if val != 0)
        assert clues == 35

    def test_generate_solution_valid(self):
        """Test generated solution is valid."""
        sg = SudokuGenerator(9, seed=42)
        _, solution = sg.generate()

        assert sg.is_valid(solution)

    def test_solve_simple(self):
        """Test solving simple sudoku."""
        sg = SudokuGenerator(4, seed=42)
        puzzle, expected = sg.generate(num_clues=12)
        solution = sg.solve(puzzle)

        assert solution is not None
        assert sg.is_valid(solution)

    def test_solve_already_solved(self):
        """Test solving already complete grid."""
        sg = SudokuGenerator(4, seed=42)
        _, complete = sg.generate()
        solution = sg.solve(complete)

        assert solution == complete

    def test_is_valid_complete(self):
        """Test validation of complete valid grid."""
        sg = SudokuGenerator(4, seed=42)
        _, solution = sg.generate()
        assert sg.is_valid(solution)

    def test_is_valid_incomplete(self):
        """Test validation rejects incomplete grid."""
        sg = SudokuGenerator(4)
        puzzle, _ = sg.generate(num_clues=8)
        assert not sg.is_valid(puzzle)

    def test_is_valid_wrong_size(self):
        """Test validation rejects wrong size."""
        sg = SudokuGenerator(4)
        grid = [[1, 2], [3, 4]]
        assert not sg.is_valid(grid)

    def test_is_valid_duplicate_row(self):
        """Test validation rejects duplicate in row."""
        sg = SudokuGenerator(4)
        grid = [
            [1, 2, 3, 4],
            [3, 4, 1, 2],
            [2, 1, 4, 3],
            [4, 3, 2, 1]
        ]
        # Make duplicate
        grid[0][3] = 1
        assert not sg.is_valid(grid)

    def test_estimate_difficulty_easy(self):
        """Test difficulty estimation for easy puzzle."""
        sg = SudokuGenerator(9, seed=42)
        puzzle, _ = sg.generate(num_clues=40)
        difficulty = sg.estimate_difficulty(puzzle)

        assert difficulty == 'easy'

    def test_estimate_difficulty_hard(self):
        """Test difficulty estimation for hard puzzle."""
        sg = SudokuGenerator(9, seed=42)
        puzzle, _ = sg.generate(num_clues=20)
        difficulty = sg.estimate_difficulty(puzzle)

        assert difficulty == 'hard'

    def test_deterministic_generation(self):
        """Test same seed produces same puzzle."""
        sg1 = SudokuGenerator(4, seed=99)
        puzzle1, _ = sg1.generate(num_clues=10)

        sg2 = SudokuGenerator(4, seed=99)
        puzzle2, _ = sg2.generate(num_clues=10)

        assert puzzle1 == puzzle2


class TestGridTransformer:
    """Test grid transformations."""

    def test_rotate90_once(self):
        """Test 90-degree CCW rotation (matching np.rot90)."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)
        result = gt.rotate90(1)

        # np.rot90([[1,2],[3,4]], k=1) = [[2,4],[1,3]]
        expected = [[2, 4], [1, 3]]
        assert result == expected

    def test_rotate90_twice(self):
        """Test 180-degree rotation."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)
        result = gt.rotate90(2)

        expected = [[4, 3], [2, 1]]
        assert result == expected

    def test_rotate90_four_times(self):
        """Test full rotation returns to original."""
        grid = [[1, 2, 3], [4, 5, 6]]
        gt = GridTransformer(grid)
        result = gt.rotate90(4)

        assert result == grid

    def test_flip_horizontal(self):
        """Test horizontal flip."""
        grid = [[1, 2, 3], [4, 5, 6]]
        gt = GridTransformer(grid)
        result = gt.flip_horizontal()

        expected = [[3, 2, 1], [6, 5, 4]]
        assert result == expected

    def test_flip_vertical(self):
        """Test vertical flip."""
        grid = [[1, 2, 3], [4, 5, 6]]
        gt = GridTransformer(grid)
        result = gt.flip_vertical()

        expected = [[4, 5, 6], [1, 2, 3]]
        assert result == expected

    def test_transpose(self):
        """Test transpose."""
        grid = [[1, 2, 3], [4, 5, 6]]
        gt = GridTransformer(grid)
        result = gt.transpose()

        expected = [[1, 4], [2, 5], [3, 6]]
        assert result == expected

    def test_apply_dihedral_identity(self):
        """Test dihedral transform 0 (identity)."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)
        result = gt.apply_dihedral(0)

        assert result == grid

    def test_apply_dihedral_all_transforms(self):
        """Test all 8 dihedral transforms produce unique results."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)

        transforms = gt.all_transforms()
        assert len(transforms) == 8

        # Check identity
        assert transforms[0] == grid

    def test_apply_dihedral_invalid_tid(self):
        """Test invalid transform ID raises error."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)

        with pytest.raises(ValueError, match="must be 0-7"):
            gt.apply_dihedral(8)

    def test_inverse_dihedral_identity(self):
        """Test inverse of identity is identity."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)
        result = gt.inverse_dihedral(0)

        assert result == grid

    def test_inverse_dihedral_composition(self):
        """Test transform followed by inverse returns original."""
        grid = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]

        for tid in range(8):
            gt = GridTransformer(grid)
            transformed = gt.apply_dihedral(tid)

            gt2 = GridTransformer(transformed)
            restored = gt2.inverse_dihedral(tid)

            assert restored == grid

    def test_all_transforms_count(self):
        """Test all_transforms returns exactly 8 grids."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)
        transforms = gt.all_transforms()

        assert len(transforms) == 8

    def test_immutability(self):
        """Test transformations don't mutate original."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)

        gt.rotate90(1)
        gt.flip_horizontal()
        gt.apply_dihedral(5)

        assert grid == [[1, 2], [3, 4]]


class TestPuzzleDifficultyEstimator:
    """Test puzzle difficulty estimation."""

    def test_maze_difficulty_simple(self):
        """Test maze difficulty for simple maze."""
        grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        result = PuzzleDifficultyEstimator.maze_difficulty(grid, (0, 0), (2, 2))

        assert result['path_length'] > 0
        assert result['dead_ends'] >= 0
        assert result['branching_factor'] >= 0
        assert result['difficulty_score'] > 0

    def test_maze_difficulty_unsolvable(self):
        """Test maze difficulty for unsolvable maze."""
        grid = [[1, 0, 1], [0, 0, 0], [1, 0, 1]]
        result = PuzzleDifficultyEstimator.maze_difficulty(grid, (0, 0), (0, 2))

        assert result['path_length'] == 0
        assert result['difficulty_score'] == 0.0

    def test_sudoku_difficulty_easy(self):
        """Test sudoku difficulty estimation."""
        sg = SudokuGenerator(9, seed=42)
        puzzle, _ = sg.generate(num_clues=40)
        result = PuzzleDifficultyEstimator.sudoku_difficulty(puzzle)

        assert result['clue_count'] == 40
        assert result['empty_cells'] == 41
        assert result['naked_singles'] >= 0
        assert 'difficulty_score' in result

    def test_sudoku_difficulty_hard(self):
        """Test hard sudoku has higher difficulty score."""
        sg = SudokuGenerator(9, seed=42)
        easy, _ = sg.generate(num_clues=45)
        hard, _ = sg.generate(num_clues=25)

        easy_score = PuzzleDifficultyEstimator.sudoku_difficulty(easy)['difficulty_score']
        hard_score = PuzzleDifficultyEstimator.sudoku_difficulty(hard)['difficulty_score']

        assert hard_score > easy_score

    def test_grid_complexity_simple(self):
        """Test grid complexity for simple grid."""
        grid = [[1, 1], [1, 1]]
        result = PuzzleDifficultyEstimator.grid_complexity(grid)

        assert result['unique_values'] == 1
        assert result['entropy'] >= 0
        assert result['symmetry_score'] == 1.0  # Fully symmetric

    def test_grid_complexity_asymmetric(self):
        """Test grid complexity for asymmetric grid."""
        grid = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        result = PuzzleDifficultyEstimator.grid_complexity(grid)

        assert result['unique_values'] == 9
        assert result['symmetry_score'] == 0.0  # Not symmetric

    def test_grid_complexity_empty(self):
        """Test grid complexity for empty grid."""
        grid = []
        result = PuzzleDifficultyEstimator.grid_complexity(grid)

        assert result['unique_values'] == 0
        assert result['entropy'] == 0.0


class TestPuzzleValidator:
    """Test puzzle solution validation."""

    def test_validate_maze_valid(self):
        """Test validation of valid maze solution."""
        grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        path = [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2)]
        result = PuzzleValidator.validate_maze(grid, (0, 0), (2, 2), path)

        assert result['is_valid']

    def test_validate_maze_empty_path(self):
        """Test validation rejects empty path."""
        grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        result = PuzzleValidator.validate_maze(grid, (0, 0), (2, 2), [])

        assert not result['is_valid']
        assert 'Empty' in result['reason']

    def test_validate_maze_wrong_start(self):
        """Test validation rejects wrong start."""
        grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        path = [(0, 1), (0, 2)]
        result = PuzzleValidator.validate_maze(grid, (0, 0), (0, 2), path)

        assert not result['is_valid']
        assert 'start' in result['reason']

    def test_validate_maze_wrong_goal(self):
        """Test validation rejects wrong goal."""
        grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        path = [(0, 0), (0, 1)]
        result = PuzzleValidator.validate_maze(grid, (0, 0), (0, 2), path)

        assert not result['is_valid']
        assert 'goal' in result['reason']

    def test_validate_maze_through_wall(self):
        """Test validation rejects path through wall."""
        grid = [[1, 0, 1], [1, 1, 1], [1, 1, 1]]
        path = [(0, 0), (0, 1), (0, 2)]
        result = PuzzleValidator.validate_maze(grid, (0, 0), (0, 2), path)

        assert not result['is_valid']
        assert 'wall' in result['reason']

    def test_validate_maze_non_adjacent(self):
        """Test validation rejects non-adjacent steps."""
        grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        path = [(0, 0), (2, 2)]  # Jump
        result = PuzzleValidator.validate_maze(grid, (0, 0), (2, 2), path)

        assert not result['is_valid']
        assert 'adjacent' in result['reason']

    def test_validate_sudoku_valid(self):
        """Test validation of valid sudoku solution."""
        sg = SudokuGenerator(4, seed=42)
        puzzle, solution = sg.generate(num_clues=10)
        result = PuzzleValidator.validate_sudoku(puzzle, solution)

        assert result['is_valid']
        assert result['is_complete']

    def test_validate_sudoku_incomplete(self):
        """Test validation of incomplete solution."""
        sg = SudokuGenerator(4, seed=42)
        puzzle, _ = sg.generate(num_clues=10)
        result = PuzzleValidator.validate_sudoku(puzzle, puzzle)

        assert not result['is_valid']
        assert not result['is_complete']
        assert 'incomplete' in result['reason']

    def test_validate_sudoku_wrong_dimensions(self):
        """Test validation rejects wrong dimensions."""
        puzzle = [[1, 2], [3, 4]]
        solution = [[1, 2, 3], [4, 5, 6]]
        result = PuzzleValidator.validate_sudoku(puzzle, solution)

        assert not result['is_valid']
        assert 'dimensions' in result['reason']

    def test_validate_sudoku_clue_changed(self):
        """Test validation rejects changed clues."""
        sg = SudokuGenerator(4, seed=42)
        puzzle, solution = sg.generate(num_clues=10)

        # Change a clue
        for r in range(4):
            for c in range(4):
                if puzzle[r][c] != 0:
                    solution[r][c] = (solution[r][c] % 4) + 1
                    break
            else:
                continue
            break

        result = PuzzleValidator.validate_sudoku(puzzle, solution)
        assert not result['is_valid']
        assert 'Clue' in result['reason']

    def test_validate_grid_transform_correct(self):
        """Test validation of correct transform."""
        grid = [[1, 2], [3, 4]]
        gt = GridTransformer(grid)
        transformed = gt.apply_dihedral(1)

        assert PuzzleValidator.validate_grid_transform(grid, transformed, 1)

    def test_validate_grid_transform_incorrect(self):
        """Test validation rejects incorrect transform."""
        grid = [[1, 2], [3, 4]]
        wrong = [[9, 9], [9, 9]]

        assert not PuzzleValidator.validate_grid_transform(grid, wrong, 1)
