import numpy as np
from game import Game

class TetrisEnvironment:
    def __init__(self):
        self.game = None
        self.reset()

    @staticmethod
    def normalize(coords):
        min_x = min(x for x, y in coords)
        min_y = min(y for x, y in coords)

        return tuple(sorted((x - min_x, y - min_y) for x, y in coords))

    def reset(self):
        self.game = Game("student")
        return self.extract_state()

    def get_piece_features(self, piece):
        shapes = [
            ((0, 0), (0, 1), (0, 2), (0, 3)),
            ((0, 0), (0, 1), (1, 0), (1, 1)),
            ((0, 0), (1, 0), (1, 1), (2, 0)),
            ((0, 0), (0, 1), (0, 2), (1, 0)),
            ((0, 0), (1, 0), (1, 1), (1, 2)),
            ((0, 0), (1, 0), (1, 1), (2, 1)),
            ((0, 1), (1, 0), (1, 1), (2, 0))
        ]

        features = np.zeros(7, dtype=np.float32)

        if piece is None:
            return features

        piece_shape = self.normalize(piece.body)

        for i, shape in enumerate(shapes):
            if piece_shape == self.normalize(shape):
                features[i] = 1.0
                break

        return features

    def get_next_piece(self):
        for attribute in ("next_piece", "preview_piece"):
            piece = getattr(self.game, attribute, None)

            if piece is not None:
                return piece

        return None

    def get_board_features(self):
        board = self.game.board
        heights = np.array(board.heights, dtype=np.float32)
        holes = np.zeros(board.width, dtype=np.float32)
        depth = 0

        for col in range(board.width):
            column_height = int(board.heights[col])

            for row in range(column_height):
                if not board.board[row][col]:
                    holes[col] += 1
                    depth += column_height - row

        aggregate_height = heights.sum()
        max_height = heights.max()
        bumpiness = np.abs(np.diff(heights)).sum()
        
        return (heights, holes, aggregate_height, max_height, bumpiness, depth)

    def extract_state(self):
        (heights, holes, aggregate_height, max_height, bumpiness, depth) = self.get_board_features()

        current_piece = self.game.curr_piece
        next_piece = self.get_next_piece()
        
        current_features = self.get_piece_features(current_piece)
        next_features = self.get_piece_features(next_piece)

        state = np.concatenate([
            heights / 20.0,
            holes / 20.0,
            np.array([aggregate_height / 200.0, max_height / 20.0, bumpiness / 180.0, holes.sum() / 20.0], dtype=np.float32),
            current_features,
            next_features
        ])

        return state.astype(np.float32)

    def get_valid_actions(self):
        board = self.game.board
        original_piece = self.game.curr_piece
        valid_actions = []
        current_piece = original_piece
        seen = set()

        for rotation in range(4):
            signature = self.normalize(current_piece.body)

            if signature not in seen:
                seen.add(signature)
                width = len(current_piece.skirt)

                for x in range(board.width - width + 1):
                    action = rotation * 10 + x
                    y = board.drop_height(current_piece, x)
                    valid = True

                    for bx, by in current_piece.body:
                        tx = x + bx
                        ty = y + by

                        if (tx < 0 or tx >= board.width or ty < 0 or ty >= board.height + 4 or board.board[ty][tx]):
                            valid = False
                            break

                    if valid:
                        valid_actions.append(action)

            current_piece = current_piece.get_next_rotation()

        return valid_actions

    def decode_action(self, action):
        if not isinstance(action, (int, np.integer)):
            raise ValueError("Action must be an integer")
        if action < 0 or action >= 40:
            raise ValueError("Action must be between 0 and 39")

        rotation = action // 10
        x = action % 10
        piece = self.game.curr_piece

        for _ in range(rotation):
            piece = piece.get_next_rotation()

        return x, piece

    def count_holes_and_depth(self):
        _, holes, _, _, _, depth = self.get_board_features()
        return int(holes.sum()), int(depth)

    def step(self, action):
        valid_actions = self.get_valid_actions()

        if action not in valid_actions:
            raise ValueError(
                f"Invalid action {action}. "
                f"Valid actions: {valid_actions}"
            )

        old_rows = self.game.rows_cleared
        (old_heights, old_holes, old_aggregate, old_max_height, old_bumpiness, old_depth) = self.get_board_features()

        x, piece = self.decode_action(action)
        y = self.game.board.drop_height(piece, x)

        self.game.curr_piece = piece
        self.game.drop(y, x=x)
        done = self.game.board.top_filled()
        lines_cleared = self.game.rows_cleared - old_rows

        (new_heights, new_holes, new_aggregate, new_max_height, new_bumpiness, new_depth) = self.get_board_features()

        holes_delta = new_holes.sum() - old_holes.sum()
        depth_delta = new_depth - old_depth
        height_delta = new_aggregate - old_aggregate
        bumpiness_delta = new_bumpiness - old_bumpiness

        line_rewards = {0: 0, 1: 10, 2: 30, 3: 60, 4: 100}

        line_reward = line_rewards.get(lines_cleared, 0)
        hole_penalty = 2.0 * max(0, holes_delta)
        depth_penalty = 0.1 * max(0, depth_delta)
        height_penalty = 0.05 * max(0, height_delta)
        bumpiness_penalty = 0.1 * max(0, bumpiness_delta)
        survival_reward = 0.5

        reward = (line_reward - hole_penalty - depth_penalty - height_penalty - bumpiness_penalty + survival_reward )

        if done:
            reward -= 15.0
            next_state = np.zeros(38, dtype=np.float32)
        else:
            next_state = self.extract_state()

        info = {
            "lines_cleared": lines_cleared,
            "pieces_dropped": self.game.pieces_dropped,
            "aggregate_height": float(new_aggregate),
            "max_height": float(new_max_height),
            "holes": int(new_holes.sum()),
            "hole_depth": int(new_depth),
            "bumpiness": float(new_bumpiness),
            "line_reward": float(line_reward),
            "hole_penalty": float(hole_penalty),
            "depth_penalty": float(depth_penalty),
            "height_penalty": float(height_penalty),
            "bumpiness_penalty": float(bumpiness_penalty),
            "survival_reward": float(survival_reward),
            "total_reward": float(reward),
            "game_over": bool(done)
        }

        return next_state, float(reward), done, info