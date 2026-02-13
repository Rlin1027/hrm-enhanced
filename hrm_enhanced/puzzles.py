"""Puzzle generation, transformation, and validation utilities.

This module provides tools for:
- Generating mazes (DFS, Prim's algorithm) and sudoku puzzles
- Applying dihedral symmetry transforms to grids
- Estimating puzzle difficulty
- Validating puzzle solutions

All operations use pure Python (no numpy/torch) for testability.
"""

import random
from collections import deque
from typing import Optional


class MazeGenerator:
    """Generate maze puzzles programmatically using DFS or Prim's algorithm."""

    def __init__(self, height: int, width: int, seed: Optional[int] = None):
        """Initialize maze generator.

        Args:
            height: Grid height (must be odd for proper maze structure)
            width: Grid width (must be odd for proper maze structure)
            seed: Random seed for reproducibility
        """
        if height < 3 or width < 3:
            raise ValueError("Height and width must be at least 3")
        if height % 2 == 0 or width % 2 == 0:
            raise ValueError("Height and width must be odd for proper maze structure")

        self.height = height
        self.width = width
        self.rng = random.Random(seed)

    def generate_dfs(self) -> tuple[list[list[int]], tuple[int, int], tuple[int, int]]:
        """Generate maze using depth-first search (recursive backtracker).

        Returns:
            grid: 2D list where 0=wall, 1=space
            start: (row, col) start position
            goal: (row, col) goal position
        """
        # Initialize grid with walls
        grid = [[0 for _ in range(self.width)] for _ in range(self.height)]

        # Start from (1, 1)
        start_r, start_c = 1, 1
        grid[start_r][start_c] = 1

        # DFS stack
        stack = [(start_r, start_c)]
        visited = {(start_r, start_c)}

        while stack:
            r, c = stack[-1]

            # Find unvisited neighbors (2 cells away)
            neighbors = []
            for dr, dc in [(0, 2), (0, -2), (2, 0), (-2, 0)]:
                nr, nc = r + dr, c + dc
                if 0 < nr < self.height - 1 and 0 < nc < self.width - 1:
                    if (nr, nc) not in visited:
                        neighbors.append((nr, nc, dr, dc))

            if neighbors:
                # Choose random neighbor
                nr, nc, dr, dc = self.rng.choice(neighbors)

                # Carve path to neighbor
                grid[r + dr // 2][c + dc // 2] = 1
                grid[nr][nc] = 1

                visited.add((nr, nc))
                stack.append((nr, nc))
            else:
                stack.pop()

        # Set start and goal
        start = (1, 1)
        goal = (self.height - 2, self.width - 2)

        return grid, start, goal

    def generate_prims(self) -> tuple[list[list[int]], tuple[int, int], tuple[int, int]]:
        """Generate maze using Prim's algorithm.

        Returns:
            grid: 2D list where 0=wall, 1=space
            start: (row, col) start position
            goal: (row, col) goal position
        """
        # Initialize grid with walls
        grid = [[0 for _ in range(self.width)] for _ in range(self.height)]

        # Start from random position
        start_r, start_c = 1, 1
        grid[start_r][start_c] = 1

        # Wall list (cells that border the maze)
        walls = []
        for dr, dc in [(0, 2), (0, -2), (2, 0), (-2, 0)]:
            nr, nc = start_r + dr, start_c + dc
            if 0 < nr < self.height - 1 and 0 < nc < self.width - 1:
                walls.append((nr, nc, start_r + dr // 2, start_c + dc // 2))

        while walls:
            # Pick random wall
            idx = self.rng.randrange(len(walls))
            nr, nc, wr, wc = walls[idx]
            walls[idx] = walls[-1]
            walls.pop()

            if grid[nr][nc] == 0:
                # Carve passage
                grid[nr][nc] = 1
                grid[wr][wc] = 1

                # Add neighboring walls
                for dr, dc in [(0, 2), (0, -2), (2, 0), (-2, 0)]:
                    nnr, nnc = nr + dr, nc + dc
                    if 0 < nnr < self.height - 1 and 0 < nnc < self.width - 1:
                        if grid[nnr][nnc] == 0:
                            walls.append((nnr, nnc, nr + dr // 2, nc + dc // 2))

        start = (1, 1)
        goal = (self.height - 2, self.width - 2)

        return grid, start, goal

    def solve_bfs(
        self,
        grid: list[list[int]],
        start: tuple[int, int],
        goal: tuple[int, int]
    ) -> Optional[list[tuple[int, int]]]:
        """Solve maze using breadth-first search.

        Args:
            grid: 2D list where 0=wall, 1=space
            start: (row, col) start position
            goal: (row, col) goal position

        Returns:
            List of (row, col) positions from start to goal, or None if unsolvable
        """
        h, w = len(grid), len(grid[0])
        queue = deque([(start, [start])])
        visited = {start}

        while queue:
            (r, c), path = queue.popleft()

            if (r, c) == goal:
                return path

            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    if grid[nr][nc] == 1 and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append(((nr, nc), path + [(nr, nc)]))

        return None

    def to_token_grid(
        self,
        grid: list[list[int]],
        start: tuple[int, int],
        goal: tuple[int, int],
        solution: Optional[list[tuple[int, int]]] = None
    ) -> list[list[int]]:
        """Convert maze to token grid.

        Token mapping: wall=1, space=2, start=3, goal=4, path=5

        Args:
            grid: 2D list where 0=wall, 1=space
            start: (row, col) start position
            goal: (row, col) goal position
            solution: Optional path to mark with token 5

        Returns:
            2D list of token IDs
        """
        h, w = len(grid), len(grid[0])
        tokens = [[1 if grid[r][c] == 0 else 2 for c in range(w)] for r in range(h)]

        # Mark path if provided
        if solution:
            for r, c in solution:
                if (r, c) != start and (r, c) != goal:
                    tokens[r][c] = 5

        # Mark start and goal (override path)
        tokens[start[0]][start[1]] = 3
        tokens[goal[0]][goal[1]] = 4

        return tokens


class SudokuGenerator:
    """Generate and solve sudoku puzzles."""

    def __init__(self, size: int = 9, seed: Optional[int] = None):
        """Initialize sudoku generator.

        Args:
            size: Grid size (9 or 4 supported)
            seed: Random seed for reproducibility
        """
        if size not in [4, 9]:
            raise ValueError("Only size 4 and 9 are supported")

        self.size = size
        self.box_size = int(size ** 0.5)
        self.rng = random.Random(seed)

    def generate(
        self,
        num_clues: Optional[int] = None
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Generate a sudoku puzzle and its solution.

        Args:
            num_clues: Number of given clues (defaults based on size)

        Returns:
            puzzle: 2D list with clues (0 = empty)
            solution: Complete solved grid
        """
        # Generate complete solution
        solution = self._generate_solution()

        # Remove cells to create puzzle
        if num_clues is None:
            num_clues = self.size * 3 if self.size == 9 else 8

        puzzle = [row[:] for row in solution]
        cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        self.rng.shuffle(cells)

        num_to_remove = self.size * self.size - num_clues
        for r, c in cells[:num_to_remove]:
            puzzle[r][c] = 0

        return puzzle, solution

    def _generate_solution(self) -> list[list[int]]:
        """Generate a complete valid sudoku solution."""
        grid = [[0] * self.size for _ in range(self.size)]
        # Solver with randomized value ordering produces random valid solutions
        success = self._solve_recursive(grid)
        assert success, "Failed to generate sudoku solution"
        return grid

    def solve(self, grid: list[list[int]]) -> Optional[list[list[int]]]:
        """Solve sudoku using backtracking.

        Args:
            grid: 2D list with clues (0 = empty)

        Returns:
            Solved grid or None if unsolvable
        """
        solution = [row[:] for row in grid]
        if self._solve_recursive(solution):
            return solution
        return None

    def _solve_recursive(self, grid: list[list[int]]) -> bool:
        """Recursive backtracking solver."""
        # Find empty cell
        for r in range(self.size):
            for c in range(self.size):
                if grid[r][c] == 0:
                    # Try values 1-size
                    nums = list(range(1, self.size + 1))
                    self.rng.shuffle(nums)

                    for num in nums:
                        if self._is_safe(grid, r, c, num):
                            grid[r][c] = num

                            if self._solve_recursive(grid):
                                return True

                            grid[r][c] = 0

                    return False

        return True

    def _is_safe(self, grid: list[list[int]], row: int, col: int, num: int) -> bool:
        """Check if placing num at (row, col) is valid."""
        # Check row
        if num in grid[row]:
            return False

        # Check column
        if any(grid[r][col] == num for r in range(self.size)):
            return False

        # Check box
        box_r = (row // self.box_size) * self.box_size
        box_c = (col // self.box_size) * self.box_size
        for r in range(box_r, box_r + self.box_size):
            for c in range(box_c, box_c + self.box_size):
                if grid[r][c] == num:
                    return False

        return True

    def is_valid(self, grid: list[list[int]]) -> bool:
        """Check if grid is a valid complete solution.

        Args:
            grid: 2D list of values

        Returns:
            True if valid and complete
        """
        if len(grid) != self.size or any(len(row) != self.size for row in grid):
            return False

        # Work on a copy to avoid mutating input
        check_grid = [row[:] for row in grid]

        for r in range(self.size):
            for c in range(self.size):
                val = check_grid[r][c]
                if val < 1 or val > self.size:
                    return False

                # Temporarily clear cell and check if placement is valid
                check_grid[r][c] = 0
                if not self._is_safe(check_grid, r, c, val):
                    return False
                check_grid[r][c] = val

        return True

    def estimate_difficulty(self, puzzle: list[list[int]]) -> str:
        """Estimate puzzle difficulty based on clue count.

        Args:
            puzzle: 2D list with clues (0 = empty)

        Returns:
            'easy', 'medium', or 'hard'
        """
        clues = sum(1 for row in puzzle for val in row if val != 0)

        if self.size == 9:
            if clues >= 36:
                return 'easy'
            elif clues >= 27:
                return 'medium'
            else:
                return 'hard'
        else:  # size == 4
            if clues >= 10:
                return 'easy'
            elif clues >= 7:
                return 'medium'
            else:
                return 'hard'


class GridTransformer:
    """Apply symmetry transforms to grids."""

    def __init__(self, grid: list[list[int]]):
        """Initialize with a grid.

        Args:
            grid: 2D list of values
        """
        self.grid = grid
        self.height = len(grid)
        self.width = len(grid[0]) if grid else 0

    def rotate90(self, k: int = 1) -> list[list[int]]:
        """Rotate grid k*90 degrees counter-clockwise (matching np.rot90).

        Args:
            k: Number of 90-degree CCW rotations

        Returns:
            Rotated grid
        """
        result = [row[:] for row in self.grid]
        k = k % 4

        for _ in range(k):
            h, w = len(result), len(result[0])
            result = [[result[c][w - 1 - r] for c in range(h)] for r in range(w)]

        return result

    def flip_horizontal(self) -> list[list[int]]:
        """Flip grid horizontally (left-right).

        Returns:
            Flipped grid
        """
        return [row[::-1] for row in self.grid]

    def flip_vertical(self) -> list[list[int]]:
        """Flip grid vertically (top-bottom).

        Returns:
            Flipped grid
        """
        return self.grid[::-1]

    def transpose(self) -> list[list[int]]:
        """Transpose grid (swap rows and columns).

        Returns:
            Transposed grid
        """
        if not self.grid:
            return []
        return [[self.grid[r][c] for r in range(self.height)]
                for c in range(self.width)]

    def apply_dihedral(self, tid: int) -> list[list[int]]:
        """Apply dihedral group transform (D4).

        Transform IDs (matching original HRM code's dihedral_transform):
        0: identity
        1: rotate 90 CCW (np.rot90 k=1)
        2: rotate 180 (np.rot90 k=2)
        3: rotate 270 CCW (np.rot90 k=3)
        4: flip horizontal (np.fliplr)
        5: flip vertical (np.flipud)
        6: transpose (arr.T)
        7: anti-diagonal reflection (np.fliplr(np.rot90(k=1)))

        Args:
            tid: Transform ID (0-7)

        Returns:
            Transformed grid
        """
        if not 0 <= tid <= 7:
            raise ValueError(f"Transform ID must be 0-7, got {tid}")

        if tid == 0:
            return [row[:] for row in self.grid]
        elif tid == 1:
            return self.rotate90(1)
        elif tid == 2:
            return self.rotate90(2)
        elif tid == 3:
            return self.rotate90(3)
        elif tid == 4:
            return self.flip_horizontal()
        elif tid == 5:
            return self.flip_vertical()
        elif tid == 6:
            return self.transpose()
        else:  # tid == 7
            rotated = GridTransformer(self.rotate90(1))
            return rotated.flip_horizontal()

    def all_transforms(self) -> list[list[list[int]]]:
        """Get all 8 dihedral transforms.

        Returns:
            List of 8 transformed grids
        """
        return [self.apply_dihedral(i) for i in range(8)]

    def inverse_dihedral(self, tid: int) -> list[list[int]]:
        """Apply inverse dihedral transform.

        Args:
            tid: Transform ID (0-7)

        Returns:
            Inverse-transformed grid
        """
        # Inverse mapping (matching DIHEDRAL_INVERSE = [0, 3, 2, 1, 4, 5, 6, 7])
        inverse_map = {0: 0, 1: 3, 2: 2, 3: 1, 4: 4, 5: 5, 6: 6, 7: 7}
        return self.apply_dihedral(inverse_map[tid])


class PuzzleDifficultyEstimator:
    """Estimate puzzle difficulty metrics."""

    @staticmethod
    def maze_difficulty(
        grid: list[list[int]],
        start: tuple[int, int],
        goal: tuple[int, int]
    ) -> dict:
        """Estimate maze difficulty.

        Args:
            grid: 2D list where 0=wall, 1=space
            start: Start position
            goal: Goal position

        Returns:
            Dict with path_length, dead_ends, branching_factor, difficulty_score
        """
        # Find solution path
        mg = MazeGenerator(len(grid), len(grid[0]))
        path = mg.solve_bfs(grid, start, goal)

        if not path:
            return {
                'path_length': 0,
                'dead_ends': 0,
                'branching_factor': 0.0,
                'difficulty_score': 0.0
            }

        # Count dead ends and junctions
        h, w = len(grid), len(grid[0])
        dead_ends = 0
        junctions = 0

        for r in range(h):
            for c in range(w):
                if grid[r][c] == 1:
                    neighbors = sum(
                        1 for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]
                        if 0 <= r + dr < h and 0 <= c + dc < w
                        and grid[r + dr][c + dc] == 1
                    )
                    if neighbors == 1:
                        dead_ends += 1
                    elif neighbors > 2:
                        junctions += 1

        branching_factor = junctions / max(1, len(path))
        difficulty_score = (len(path) * 0.3 + dead_ends * 0.4 + junctions * 0.3)

        return {
            'path_length': len(path),
            'dead_ends': dead_ends,
            'branching_factor': round(branching_factor, 3),
            'difficulty_score': round(difficulty_score, 2)
        }

    @staticmethod
    def sudoku_difficulty(puzzle: list[list[int]]) -> dict:
        """Estimate sudoku difficulty.

        Args:
            puzzle: 2D list with clues (0 = empty)

        Returns:
            Dict with clue_count, empty_cells, naked_singles, difficulty_score
        """
        size = len(puzzle)
        clues = sum(1 for row in puzzle for val in row if val != 0)
        empty = size * size - clues

        # Count naked singles (cells with only one possible value)
        sg = SudokuGenerator(size)
        naked_singles = 0

        for r in range(size):
            for c in range(size):
                if puzzle[r][c] == 0:
                    possible = [
                        num for num in range(1, size + 1)
                        if sg._is_safe(puzzle, r, c, num)
                    ]
                    if len(possible) == 1:
                        naked_singles += 1

        # Difficulty score: fewer clues = harder
        difficulty_score = empty * 1.5 - naked_singles * 0.5

        return {
            'clue_count': clues,
            'empty_cells': empty,
            'naked_singles': naked_singles,
            'difficulty_score': round(difficulty_score, 2)
        }

    @staticmethod
    def grid_complexity(grid: list[list[int]]) -> dict:
        """Estimate generic grid complexity.

        Args:
            grid: 2D list of values

        Returns:
            Dict with unique_values, entropy, symmetry_score
        """
        if not grid or not grid[0]:
            return {'unique_values': 0, 'entropy': 0.0, 'symmetry_score': 0.0}

        flat = [val for row in grid for val in row]
        unique = len(set(flat))

        # Calculate Shannon entropy
        import math
        from collections import Counter
        counts = Counter(flat)
        total = len(flat)
        entropy = -sum((c / total) * math.log2(c / total) if c > 0 else 0 for c in counts.values())

        # Check symmetry (horizontal, vertical)
        gt = GridTransformer(grid)
        h_sym = gt.flip_horizontal() == grid
        v_sym = gt.flip_vertical() == grid
        symmetry_score = (h_sym + v_sym) / 2.0

        return {
            'unique_values': unique,
            'entropy': round(entropy, 3),
            'symmetry_score': symmetry_score
        }


class PuzzleValidator:
    """Validate puzzle solutions."""

    @staticmethod
    def validate_maze(
        grid: list[list[int]],
        start: tuple[int, int],
        goal: tuple[int, int],
        solution_path: list[tuple[int, int]]
    ) -> dict:
        """Validate maze solution.

        Args:
            grid: 2D list where 0=wall, 1=space
            start: Start position
            goal: Goal position
            solution_path: Proposed path

        Returns:
            Dict with is_valid (bool) and reason (str)
        """
        if not solution_path:
            return {'is_valid': False, 'reason': 'Empty path'}

        if solution_path[0] != start:
            return {'is_valid': False, 'reason': 'Path does not start at start position'}

        if solution_path[-1] != goal:
            return {'is_valid': False, 'reason': 'Path does not end at goal position'}

        h, w = len(grid), len(grid[0])

        # Check each step
        for i in range(len(solution_path)):
            r, c = solution_path[i]

            # Check bounds
            if not (0 <= r < h and 0 <= c < w):
                return {'is_valid': False, 'reason': f'Position {(r, c)} out of bounds'}

            # Check not a wall
            if grid[r][c] == 0:
                return {'is_valid': False, 'reason': f'Position {(r, c)} is a wall'}

            # Check adjacency
            if i > 0:
                pr, pc = solution_path[i - 1]
                if abs(r - pr) + abs(c - pc) != 1:
                    return {'is_valid': False, 'reason': f'Non-adjacent steps {(pr, pc)} to {(r, c)}'}

        return {'is_valid': True, 'reason': 'Valid solution'}

    @staticmethod
    def validate_sudoku(
        puzzle: list[list[int]],
        solution: list[list[int]]
    ) -> dict:
        """Validate sudoku solution.

        Args:
            puzzle: 2D list with clues (0 = empty)
            solution: Proposed complete solution

        Returns:
            Dict with is_valid (bool), reason (str), is_complete (bool)
        """
        size = len(puzzle)

        if len(solution) != size or any(len(row) != size for row in solution):
            return {
                'is_valid': False,
                'reason': 'Solution has incorrect dimensions',
                'is_complete': False
            }

        # Check clues are preserved
        for r in range(size):
            for c in range(size):
                if puzzle[r][c] != 0 and puzzle[r][c] != solution[r][c]:
                    return {
                        'is_valid': False,
                        'reason': f'Clue at ({r}, {c}) changed from {puzzle[r][c]} to {solution[r][c]}',
                        'is_complete': False
                    }

        # Check completeness
        is_complete = all(solution[r][c] != 0 for r in range(size) for c in range(size))

        if not is_complete:
            return {
                'is_valid': False,
                'reason': 'Solution is incomplete',
                'is_complete': False
            }

        # Validate solution
        sg = SudokuGenerator(size)
        if not sg.is_valid(solution):
            return {
                'is_valid': False,
                'reason': 'Solution violates sudoku rules',
                'is_complete': True
            }

        return {
            'is_valid': True,
            'reason': 'Valid complete solution',
            'is_complete': True
        }

    @staticmethod
    def validate_grid_transform(
        original: list[list[int]],
        transformed: list[list[int]],
        tid: int
    ) -> bool:
        """Verify dihedral transform correctness.

        Args:
            original: Original grid
            transformed: Claimed transformed grid
            tid: Transform ID (0-7)

        Returns:
            True if transformed matches expected transform
        """
        gt = GridTransformer(original)
        expected = gt.apply_dihedral(tid)
        return expected == transformed
