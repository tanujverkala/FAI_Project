import numpy as np

class SOSGameEnhanced:
    """
    Enhanced SOS Game Implementation with Tactical Intelligence
    
    State Representation:
    - 2D matrix (n×n) where: 0 = empty, 1 = 'S', 2 = 'O'
    - Current player turn
    - Score difference
    - Number of empty cells
    
    Action Space:
    - (row, col, letter) where letter ∈ {1='S', 2='O'}
    
    Reward Function:
    - AI forms a valid "SOS": +1.0 per SOS
    - AI blocks opponent's potential "SOS": +0.5
    - AI fails to block guaranteed "SOS": -1.0
    - Invalid/redundant move: -0.2
    - Game won (final score higher): +2.0
    - Game lost (final score lower): -2.0
    - Neutral move: 0
    """
    
    def __init__(self, board_size=5):
        self.board_size = board_size
        self.reset()
    
    def reset(self):
        """Reset the game board"""
        self.board = [[0 for _ in range(self.board_size)] for _ in range(self.board_size)]
        self.current_player = 1
        self.scores = {1: 0, 2: 0}
        self.game_over = False
        self.last_opponent_threats = 0
        return self.get_state()
    
    def get_state(self):
        """Get current state as numpy array"""
        return np.array(self.board)
    
    def get_state_features(self):
        """Get enhanced state representation with tactical features"""
        board_flat = np.array(self.board).flatten()
        score_diff = self.scores[self.current_player] - self.scores[3 - self.current_player]
        empty_cells = sum(1 for row in self.board for cell in row if cell == 0)
        
        return np.concatenate([
            board_flat,
            [score_diff, empty_cells, self.current_player]
        ])
    
    def get_valid_actions(self):
        """Get list of valid (row, col, letter) actions"""
        actions = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                if self.board[i][j] == 0:
                    actions.append((i, j, 1))  # Place S
                    actions.append((i, j, 2))  # Place O
        return actions
    
    def make_move(self, row, col, letter, track_missed_blocks=True):
        """
        Make a move and return (reward, done, info)
        
        Args:
            row, col: position on board
            letter: 1 for 'S', 2 for 'O'
            track_missed_blocks: whether to penalize for missing defensive opportunities
        
        Returns:
            reward: float reward value
            done: boolean indicating if game is over
            info: dict with additional information
        """
        if self.board[row][col] != 0:
            return -0.2, self.game_over, {'invalid': True}  # Invalid move penalty
        
        # Track opponent's threats before move
        opponent = 3 - self.current_player
        opponent_threats_before = self.get_immediate_win_moves(opponent) if track_missed_blocks else []
        
        # Execute move
        self.board[row][col] = letter
        sos_count = self.check_sos(row, col)
        
        info = {
            'invalid': False,
            'sos_formed': sos_count,
            'blocked_opponent': False,
            'created_threat': False,
            'missed_block': False
        }
        
        reward = 0
        
        if sos_count > 0:
            # AI forms a valid "SOS" → +1.0 per SOS
            self.scores[self.current_player] += sos_count
            reward = 1.0 * sos_count
        else:
            # Check if move blocked opponent's SOS
            opponent_threats_after = self.get_immediate_win_moves(opponent)
            
            if track_missed_blocks and len(opponent_threats_before) > 0:
                # Check if we blocked any threats
                blocked_any = len(opponent_threats_after) < len(opponent_threats_before)
                if blocked_any:
                    reward += 0.5  # AI blocks opponent's potential "SOS" → +0.5
                    info['blocked_opponent'] = True
                else:
                    # AI fails to block guaranteed "SOS" → -1.0
                    reward -= 1.0
                    info['missed_block'] = True
            
            # Check if move creates a threat (setup for future SOS)
            if self.creates_threat(row, col, letter):
                reward += 0.2  # Small bonus for creating threats
                info['created_threat'] = True
            
            # Switch player
            self.current_player = 3 - self.current_player
        
        # Check if game is over
        if self.is_board_full():
            self.game_over = True
            player_score = self.scores[1] if self.current_player == 1 else self.scores[2]
            opponent_score = self.scores[2] if self.current_player == 1 else self.scores[1]
            
            if player_score > opponent_score:
                # Game won (final score higher) → +2.0
                reward += 2.0
            elif player_score < opponent_score:
                # Game lost (final score lower) → -2.0
                reward -= 2.0
        
        return reward, self.game_over, info
    
    def check_sos(self, row, col):
        """
        Count SOS patterns formed by placing piece at (row, col)
        Based on exact sos_game_rules.js formula
        """
        count = 0
        directions = [
            {'dr': 0, 'dc': 1},   # Horizontal
            {'dr': 1, 'dc': 0},   # Vertical
            {'dr': 1, 'dc': 1},   # Diagonal \
            {'dr': 1, 'dc': -1}   # Diagonal /
        ]
        
        current_letter = self.board[row][col]
        
        for direction in directions:
            dr = direction['dr']
            dc = direction['dc']
            
            # --- Check if the new letter is the 'S' at the START of an SOS ---
            # S -> O -> S
            if current_letter == 1:  # 'S'
                r1 = row + dr
                c1 = col + dc
                r2 = row + 2 * dr
                c2 = col + 2 * dc
                
                if (0 <= r2 < self.board_size and 0 <= c2 < self.board_size and
                    self.board[r1][c1] == 2 and self.board[r2][c2] == 1):  # O and S
                    count += 1
            
            # --- Check if the new letter is the 'S' at the END of an SOS ---
            # S <- O <- S
            if current_letter == 1:  # 'S'
                r1b = row - dr
                c1b = col - dc
                r2b = row - 2 * dr
                c2b = col - 2 * dc
                
                if (0 <= r2b < self.board_size and 0 <= c2b < self.board_size and
                    self.board[r1b][c1b] == 2 and self.board[r2b][c2b] == 1):  # O and S
                    count += 1
            
            # --- Check if the new letter is the 'O' in the MIDDLE of an SOS ---
            # S -> O <- S
            if current_letter == 2:  # 'O'
                r1 = row - dr
                c1 = col - dc
                r2 = row + dr
                c2 = col + dc
                
                if (0 <= r1 < self.board_size and 0 <= c1 < self.board_size and
                    0 <= r2 < self.board_size and 0 <= c2 < self.board_size and
                    self.board[r1][c1] == 1 and self.board[r2][c2] == 1):  # S and S
                    count += 1
        
        return count
    
    def is_board_full(self):
        """Check if board is full"""
        return all(self.board[i][j] != 0 
                   for i in range(self.board_size) 
                   for j in range(self.board_size))
    
    def get_immediate_win_moves(self, player):
        """Get all moves that would immediately form SOS for given player"""
        win_moves = []
        current_player_saved = self.current_player
        self.current_player = player
        
        for i in range(self.board_size):
            for j in range(self.board_size):
                if self.board[i][j] == 0:
                    for letter in [1, 2]:  # Try both S and O
                        self.board[i][j] = letter
                        if self.check_sos(i, j) > 0:
                            win_moves.append((i, j, letter))
                        self.board[i][j] = 0
        
        self.current_player = current_player_saved
        return win_moves
    
    def creates_threat(self, row, col, letter):
        """
        Check if placing letter at (row, col) creates a potential SOS setup
        A threat is a partial SOS pattern (e.g., "S_O" or "O_S" where _ is empty)
        """
        if letter != 2:  # Only O creates threats in S-O-_ or _-O-S patterns
            return False
        
        directions = [
            (0, 1),   # Horizontal
            (1, 0),   # Vertical
            (1, 1),   # Diagonal \
            (1, -1)   # Diagonal /
        ]
        
        for dr, dc in directions:
            # Check both directions from current position
            for offset in [-1, 1]:
                r1, c1 = row + offset * dr, col + offset * dc
                r2, c2 = row + 2 * offset * dr, col + 2 * offset * dc
                
                if (0 <= r1 < self.board_size and 0 <= c1 < self.board_size and
                    0 <= r2 < self.board_size and 0 <= c2 < self.board_size):
                    
                    # Check for S-O-_ or _-O-S patterns
                    if self.board[r1][c1] == 1 and self.board[r2][c2] == 0:
                        return True
                    if self.board[r1][c1] == 0 and self.board[r2][c2] == 1:
                        return True
        
        return False
    
    def get_tactical_move(self):
        """
        Strategic Awareness Rules - Rule-based tactical intelligence
        Returns the best tactical move or None if no obvious move exists
        
        Priority:
        1. Immediate Win Detection - take winning move
        2. Immediate Block Detection - block opponent's win
        3. Setup Recognition - create double SOS opportunities
        4. None - fallback to RL policy
        """
        current_player = self.current_player
        opponent = 3 - current_player
        
        # 1. Check for immediate win
        win_moves = self.get_immediate_win_moves(current_player)
        if win_moves:
            return win_moves[0]  # Take first winning move
        
        # 2. Check if opponent can win next turn - block it
        opponent_wins = self.get_immediate_win_moves(opponent)
        if opponent_wins:
            # Block by placing same position and letter
            return opponent_wins[0]
        
        # 3. Look for setup moves (create threats)
        valid_actions = self.get_valid_actions()
        threat_moves = []
        for action in valid_actions:
            row, col, letter = action
            if self.creates_threat(row, col, letter):
                threat_moves.append(action)
        
        if threat_moves:
            return threat_moves[0]
        
        # No obvious tactical move
        return None
    
    def clone(self):
        """Create a copy of the game state"""
        game = SOSGameEnhanced(self.board_size)
        game.board = [row[:] for row in self.board]
        game.current_player = self.current_player
        game.scores = self.scores.copy()
        game.game_over = self.game_over
        return game
    
    def render(self):
        """Print the current board state"""
        symbols = {0: '.', 1: 'S', 2: 'O'}
        print("\n  " + " ".join(str(i) for i in range(self.board_size)))
        for i, row in enumerate(self.board):
            print(f"{i} " + " ".join(symbols[cell] for cell in row))
        print(f"\nScores - Player 1: {self.scores[1]}, Player 2: {self.scores[2]}")
        print(f"Current Player: {self.current_player}\n")
