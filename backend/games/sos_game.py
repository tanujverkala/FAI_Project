import numpy as np

class SOSGame:
    """
    SOS Game Implementation
    Players take turns placing 'S' or 'O' on a grid.
    Goal: Form 'SOS' sequences (horizontal, vertical, diagonal)
    """
    
    def __init__(self, size=5):
        self.size = size
        self.reset()
    
    def reset(self):
        """Reset the game to initial state"""
        self.board = np.zeros((self.size, self.size), dtype=int)  # 0: empty, 1: S, 2: O
        self.current_player = 1
        self.scores = {1: 0, 2: 0}
        self.done = False
        return self.get_state()
    
    def get_state(self):
        """Return hashable state representation"""
        return self.board.tobytes()
    
    def get_valid_actions(self):
        """Return list of valid actions (row, col, letter)"""
        actions = []
        for i in range(self.size):
            for j in range(self.size):
                if self.board[i][j] == 0:
                    actions.append((i, j, 1))  # Place 'S'
                    actions.append((i, j, 2))  # Place 'O'
        return actions
    
    def make_move(self, action):
        """
        Execute an action
        action: (row, col, letter) where letter is 1 for 'S' or 2 for 'O'
        Returns: (new_state, reward, done, info)
        """
        row, col, letter = action
        
        if self.board[row][col] != 0:
            # Invalid move
            return self.get_state(), -10, True, {'invalid_move': True}
        
        self.board[row][col] = letter
        
        # Check for SOS formations
        sos_count = self._count_new_sos(row, col)
        
        if sos_count > 0:
            self.scores[self.current_player] += sos_count
            reward = sos_count * 10
        else:
            reward = 0
            # Switch player if no SOS formed
            self.current_player = 3 - self.current_player
        
        # Check if game is done (board full)
        if len(self.get_valid_actions()) == 0:
            self.done = True
            # Bonus for winning
            if self.scores[1] > self.scores[2]:
                reward += 50 if self.current_player == 1 else -50
            elif self.scores[1] < self.scores[2]:
                reward += 50 if self.current_player == 2 else -50
        
        return self.get_state(), reward, self.done, {'scores': self.scores.copy()}
    
    def _count_new_sos(self, row, col):
        """Count new SOS sequences formed by the last move"""
        count = 0
        directions = [
            [(0, -1), (0, 1)],   # Horizontal
            [(-1, 0), (1, 0)],   # Vertical
            [(-1, -1), (1, 1)],  # Diagonal \
            [(-1, 1), (1, -1)]   # Diagonal /
        ]
        
        for direction_pair in directions:
            # Check if current cell is in the middle of SOS
            d1, d2 = direction_pair
            if self._check_sos_pattern(row, col, d1, d2):
                count += 1
            
            # Check if current cell is at the start of SOS
            if self._check_sos_pattern(row, col, (0, 0), (d2[0] * 2, d2[1] * 2)):
                count += 1
            
            # Check if current cell is at the end of SOS
            if self._check_sos_pattern(row, col, (d1[0] * 2, d1[1] * 2), (0, 0)):
                count += 1
        
        return count
    
    def _check_sos_pattern(self, row, col, d1, d2):
        """Check if SOS pattern exists in given direction"""
        try:
            r1, c1 = row + d1[0], col + d1[1]
            r2, c2 = row + d2[0], col + d2[1]
            
            if (0 <= r1 < self.size and 0 <= c1 < self.size and
                0 <= r2 < self.size and 0 <= c2 < self.size):
                
                cells = sorted([
                    (row, col, self.board[row][col]),
                    (r1, c1, self.board[r1][c1]),
                    (r2, c2, self.board[r2][c2])
                ], key=lambda x: (x[0], x[1]))
                
                values = [c[2] for c in cells]
                return values == [1, 2, 1]  # S, O, S
        except:
            pass
        return False
    
    def render(self):
        """Render the board"""
        symbols = {0: '.', 1: 'S', 2: 'O'}
        print("\n  " + " ".join(str(i) for i in range(self.size)))
        for i, row in enumerate(self.board):
            print(f"{i} " + " ".join(symbols[cell] for cell in row))
        print(f"\nScores - Player 1: {self.scores[1]}, Player 2: {self.scores[2]}\n")
    
    def get_winner(self):
        """Return the winner (1, 2, or 0 for tie)"""
        if self.scores[1] > self.scores[2]:
            return 1
        elif self.scores[2] > self.scores[1]:
            return 2
        return 0
    
    def clone(self):
        """Create a copy of the game"""
        game = SOSGame(self.size)
        game.board = self.board.copy()
        game.current_player = self.current_player
        game.scores = self.scores.copy()
        game.done = self.done
        return game
