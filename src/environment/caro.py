from typing import Optional

import torch
from torch import zeros


class Board:
    def __init__(self, size: int = 3, win_length: int = 3, is_restricted: bool = False):
        self.current_player = 0
        self.state = zeros((2, size * size), dtype=torch.float32, requires_grad=False)
        self.size = size
        self.m = win_length
        self.done = False
        self.is_restricted = is_restricted

    def render_board(self, printable=False):
        screen = [[0 for j in range(self.size)] for i in range(self.size)]
        c_i = 0
        for i in range(self.size):
            for j in range(self.size):
                screen[i][j] = int(self.state[0][c_i].item()) + int(self.state[1][c_i].item() * 2)
                c_i += 1
        if printable:
            print('-' * (self.size * 4))
            for i in range(self.size):
                print(screen[i])
            print('-' * (self.size * 4))
        return screen

    def get_canonical_state(self):
        if self.current_player == 1:
            return self.state[[1, 0], :]
        return self.state.clone()

    def reset(self):
        self.current_player = 0
        self.state.zero_()
        self.done = False
        return {'next_state': self.get_canonical_state(), 'winner': None, 'done': False}

    def play(self, index: int):
        # this one will return json like object (next_state, winner, done)
        if not (0 <= index < len(self.state[0])):
            raise ValueError('Move out of range')
        if self.done:
            raise Exception('Game is done, please reset the board')
        if self.state[0][index].item() != 0.0 or self.state[1][index].item() != 0.0:
            raise ValueError('Invalid move')
        self.state[self.current_player][index] = 1
        win_check = self.check_win(current_index=index, is_restricted=self.is_restricted)
        if win_check == -1:
            self.done = True
            return {'next_state': self.get_canonical_state(), 'winner': -1, 'done': True}
        if win_check == 1:
            self.done = True
            return {'next_state': self.get_canonical_state(), 'winner': self.current_player, 'done': True}
        self.current_player = (self.current_player + 1) % 2
        return {'next_state': self.get_canonical_state(), 'winner': None, 'done': False}

    def check_win(self, current_index: int, is_restricted: bool = False):
        check_vectors = [[0, 1], [1, 0], [1, 1], [1, -1]]
        current_x = current_index % self.size
        current_y = current_index // self.size
        player_state = self.state[self.current_player].numpy(force=True)
        opponent_state = self.state[(self.current_player + 1) % 2].numpy(force=True)
        for dx, dy in check_vectors:
            counter = 1
            block_end = 0
            # forward direction
            for step in range(1, self.m + 1):
                check_x = current_x + step * dx
                check_y = current_y + step * dy
                if 0 <= check_x < self.size and 0 <= check_y < self.size:
                    check_index = check_y * self.size + check_x
                    if int(player_state[check_index]) == 1:
                        counter += 1
                    else:
                        if int(opponent_state[check_index]) == 1:
                            block_end += 1
                        break
                else:
                    break
            # backward direction
            for step in range(1, self.m + 1):
                check_x = current_x - step * dx
                check_y = current_y - step * dy
                if 0 <= check_x < self.size and 0 <= check_y < self.size:
                    check_index = check_y * self.size + check_x
                    if int(player_state[check_index]) == 1:
                        counter += 1
                    else:
                        if int(opponent_state[check_index]) == 1:
                            block_end += 1
                        break
                else:
                    break
            if not is_restricted and counter >= self.m:
                return 1
            if is_restricted and counter == self.m and block_end < 2:
                return 1
        # check for tie
        total_move = self.state.sum().item()
        if total_move == self.size * self.size:
            return -1
        return 0

    def get_legal_mask(self, radius: Optional[int] = None):
        occupied = self.state[0] + self.state[1]
        if radius is None or not occupied.any().item():
            return (occupied == 0).tolist()
        board_view = occupied.view(1, self.size, self.size)
        kernel = 2 * radius + 1
        expanded = torch.nn.functional.max_pool2d(board_view, kernel_size=kernel, stride=1, padding=radius).view(-1)
        return ((expanded == 1) & (occupied == 0)).tolist()
