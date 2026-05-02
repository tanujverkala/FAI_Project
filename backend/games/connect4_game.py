import numpy as np

class Connect4Game:
    """
    Connect4 Game Implementation
    Players take turns dropping pieces into columns.
    Goal: Connect 4 pieces in a row (horizontal, vertical, or diagonal)
    """
    
    def __init__(self, rows=6, cols=7):
        self.rows = rows
        self.cols = cols
        self.reset()
    
    def reset(self):
        """Reset the game to initial state"""
        self.board = np.zeros((self.rows, self.cols), dtype=int)  # 0: empty, 1: player1, 2: player2
        self.current_player = 1
        self.done = False
        self.winner = 0
        return self.get_state()
    
    def get_state(self):
        """Return hashable state representation"""
        return self.board.tobytes()
    
    def get_valid_actions(self):
        """Return list of valid columns to drop a piece"""
        return [col for col in range(self.cols) if self.board[0][col] == 0]
    
    def make_move(self, action):
        """
        Execute an action (drop piece in column)
        action: column number (0 to cols-1)
        Returns: (new_state, reward, done, info)
        """
        col = action
        
        # Check if column is valid
        if col < 0 or col >= self.cols or self.board[0][col] != 0:
            return self.get_state(), -10, True, {'invalid_move': True}
        
        # Find the lowest empty row in this column
        row = self._get_lowest_empty_row(col)
        
        if row == -1:
            return self.get_state(), -10, True, {'invalid_move': True}
        
        # Place the piece
        self.board[row][col] = self.current_player
        
        # Check for win
        if self._check_win(row, col):
            self.done = True
            self.winner = self.current_player
            return self.get_state(), 100, True, {'winner': self.winner}
        
        # Check for tie
        if len(self.get_valid_actions()) == 0:
            self.done = True
            self.winner = 0
            return self.get_state(), 0, True, {'winner': 0}
        
        # Switch player
        self.current_player = 3 - self.current_player
        
        return self.get_state(), 0, False, {}
    
    def _get_lowest_empty_row(self, col):
        """Find the lowest empty row in a column"""
        for row in range(self.rows - 1, -1, -1):
            if self.board[row][col] == 0:
                return row
        return -1
    
    def _check_win(self, row, col):
        """Check if the last move resulted in a win"""
        player = self.board[row][col]
        
        # Horizontal check
        if self._check_direction(row, col, 0, 1, player) >= 4:
            return True
        
        # Vertical check
        if self._check_direction(row, col, 1, 0, player) >= 4:
            return True
        
        # Diagonal (/) check
        if self._check_direction(row, col, -1, 1, player) >= 4:
            return True
        
        # Diagonal (\) check
        if self._check_direction(row, col, 1, 1, player) >= 4:
            return True
        
        return False
    
    def _check_direction(self, row, col, delta_row, delta_col, player):
        """Count consecutive pieces in a given direction"""
        count = 1  # Count the current piece
        
        # Check in positive direction
        r, c = row + delta_row, col + delta_col
        while 0 <= r < self.rows and 0 <= c < self.cols and self.board[r][c] == player:
            count += 1
            r += delta_row
            c += delta_col
        
        # Check in negative direction
        r, c = row - delta_row, col - delta_col
        while 0 <= r < self.rows and 0 <= c < self.cols and self.board[r][c] == player:
            count += 1
            r -= delta_row
            c -= delta_col
        
        return count
    
    def render(self):
        """Render the board"""
        symbols = {0: '.', 1: 'X', 2: 'O'}
        print("\n " + " ".join(str(i) for i in range(self.cols)))
        for row in self.board:
            print(" " + " ".join(symbols[cell] for cell in row))
        print()
    
    def get_winner(self):
        """Return the winner (1, 2, or 0 for tie)"""
        return self.winner
    
    def clone(self):
        """Create a copy of the game"""
        game = Connect4Game(self.rows, self.cols)
        game.board = self.board.copy()
        game.current_player = self.current_player
        game.done = self.done
        game.winner = self.winner
        return game
