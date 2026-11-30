import numpy as np
from agent import DQNAgent

class CUSTOM_AI_MODEL:
    def __init__(self):
        self.agent = None

    def load_agent(self):
        if self.agent is not None:
            return

        self.agent = DQNAgent(input_size=38)
        self.agent.load("saved_models/finetune_best.pth", load_memory=False)
        self.agent.epsilon = 0.0
        self.agent.model.eval()

    @staticmethod
    def normalize(coords):
        min_x = min(x for x, y in coords)
        min_y = min(y for x, y in coords)

        return tuple(sorted((x - min_x, y - min_y) for x, y in coords))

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

    def get_next_piece(self, game):
        for attribute in ("next_piece", "preview_piece"):
            piece = getattr(game, attribute, None)

            if piece is not None:
                return piece

        return None

    def extract_state(self, board, piece, next_piece=None):
        heights = np.array(board.heights, dtype=np.float32)
        holes = np.zeros(board.width, dtype=np.float32)
        depth = 0

        # Match the training environment's hole calculation.
        for col in range(board.width):
            column_height = int(board.heights[col])

            for row in range(column_height):
                if not board.board[row][col]:
                    holes[col] += 1
                    depth += column_height - row

        aggregate_height = heights.sum()
        max_height = heights.max()
        bumpiness = np.abs(np.diff(heights)).sum()

        current_features = self.get_piece_features(piece)
        next_features = self.get_piece_features(next_piece)

        state = np.concatenate([
            heights / 20.0,
            holes / 20.0,
            np.array([aggregate_height / 200.0, max_height / 20.0, bumpiness / 180.0, holes.sum() / 20.0], dtype=np.float32),
            current_features,
            next_features
        ])

        state = state.astype(np.float32)

        if state.shape != (38,):
            raise ValueError(f"Expected 38 features, got {state.shape}")

        return state

    def get_valid_actions(self, board, original_piece):
        valid_actions = []
        current_piece = original_piece
        seen = set()

        for rotation in range(4):
            signature = self.normalize(current_piece.body)

            if signature not in seen:
                seen.add(signature)
                width = len(current_piece.skirt)

                for x in range(board.width - width + 1):
                    y = board.drop_height(current_piece, x)
                    valid = True

                    for bx, by in current_piece.body:
                        tx = x + bx
                        ty = y + by

                        if (tx < 0 or tx >= board.width or ty < 0 or ty >= board.height + 4 or board.board[ty][tx]):
                            valid = False
                            break

                    if valid:
                        valid_actions.append(rotation * 10 + x)

            current_piece = current_piece.get_next_rotation()

        return valid_actions

    def decode_action(self, action, original_piece):
        rotation = action // 10
        x = action % 10

        piece = original_piece

        for _ in range(rotation):
            piece = piece.get_next_rotation()

        return x, piece

    def get_best_move(self, board, curr_piece, next_piece=None):
        self.load_agent()

        state = self.extract_state(board, curr_piece, next_piece)
        valid_actions = self.get_valid_actions(board, curr_piece)

        if not valid_actions:
            return 0, curr_piece

        action = self.agent.select_action(state, valid_actions, explore=False)
        x, piece = self.decode_action(action, curr_piece)

        return x, piece