"""
Base Agent with Tactical Intelligence
Combines RL learning with rule-based tactical moves
"""

import random
from abc import ABC, abstractmethod

class TacticalAgent(ABC):
    """
    Base class for agents with tactical intelligence
    All agents inherit this to get smart move selection
    """
    
    def __init__(self):
        self.use_tactics = True  # Enable tactical overrides
    
    @abstractmethod
    def get_rl_action(self, state, valid_actions, training=True):
        """Get action from RL algorithm (Q-Learning, SARSA, etc.)"""
        pass
    
    def get_action(self, game, valid_actions, training=True):
        """
        Smart action selection with tactical overrides
        
        Priority:
        1. If we can win immediately -> take it
        2. If opponent can win next -> block it
        3. If we can set up a winning position -> do it
        4. Else use RL algorithm
        """
        if not self.use_tactics or training:
            # During training, use pure RL (with epsilon-greedy)
            return self.get_rl_action(game.get_state(), valid_actions, training)
        
        # During inference, add tactical intelligence
        game_type = type(game).__name__
        
        if game_type == 'SOSGame':
            tactical_move = self._get_sos_tactical_move(game, valid_actions)
        elif game_type == 'Connect4Game':
            tactical_move = self._get_connect4_tactical_move(game, valid_actions)
        else:
            tactical_move = None
        
        if tactical_move is not None:
            return tactical_move
        
        # No tactical move found, use RL
        return self.get_rl_action(game.get_state(), valid_actions, training=False)
    
    def _get_sos_tactical_move(self, game, valid_actions):
        """
        SOS Tactical Intelligence:
        1. Complete SOS to score
        2. Block opponent's potential SOS
        3. Set up future SOS opportunities
        """
        # Check if we can complete an SOS
        for action in valid_actions:
            row, col, letter = action
            if self._completes_sos(game, row, col, letter):
                return action
        
        # Check if we need to block opponent
        blocking_move = self._find_sos_blocking_move(game, valid_actions)
        if blocking_move:
            return blocking_move
        
        # Look for setup moves (create SO or _S patterns)
        setup_move = self._find_sos_setup_move(game, valid_actions)
        if setup_move:
            return setup_move
        
        return None
    
    def _completes_sos(self, game, row, col, letter):
        """Check if placing letter at (row, col) completes an SOS"""
        # Temporarily place the piece
        original = game.board[row][col]
        game.board[row][col] = letter
        
        # Check if this creates any SOS
        sos_count = game._count_new_sos(row, col)
        
        # Restore original state
        game.board[row][col] = original
        
        return sos_count > 0
    
    def _find_sos_blocking_move(self, game, valid_actions):
        """Find move that blocks opponent from scoring"""
        # Check each valid position for opponent
        opponent_player = 3 - game.current_player
        
        for action in valid_actions:
            row, col, _ = action
            
            # Check both S and O for opponent
            for opp_letter in [1, 2]:  # S=1, O=2
                if self._completes_sos(game, row, col, opp_letter):
                    # Opponent could score here - we should block
                    # Block by placing our piece there
                    return (row, col, 1 if random.random() < 0.5 else 2)
        
        return None
    
    def _find_sos_setup_move(self, game, valid_actions):
        """Find move that sets up future SOS (creates SO or _S patterns)"""
        for action in valid_actions:
            row, col, letter = action
            if self._creates_sos_pattern(game, row, col, letter):
                return action
        return None
    
    def _creates_sos_pattern(self, game, row, col, letter):
        """Check if move creates SO or S_S pattern"""
        size = game.size
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]  # right, down, diag
        
        for dr, dc in directions:
            # Check if we're creating S-O or O-S pattern
            if letter == 2:  # Placing O
                # Check for S before and after
                r_before, c_before = row - dr, col - dc
                r_after, c_after = row + dr, col + dc
                
                if (0 <= r_before < size and 0 <= c_before < size and
                    game.board[r_before][c_before] == 1):  # S before O
                    return True
                    
                if (0 <= r_after < size and 0 <= c_after < size and
                    game.board[r_after][c_after] == 1):  # O after S
                    return True
        
        return False
    
    def _get_connect4_tactical_move(self, game, valid_actions):
        """
        Connect4 Tactical Intelligence:
        1. Win if possible
        2. Block opponent's winning move
        3. Create threats (3-in-a-row with open end)
        4. Block opponent's threats
        """
        current_player = game.current_player
        opponent = 3 - current_player
        
        # 1. Check if we can win
        for col in valid_actions:
            row = game._get_lowest_empty_row(col, game.board)
            if row != -1 and self._is_winning_move(game, row, col, current_player):
                return col
        
        # 2. Block opponent's winning move
        for col in valid_actions:
            row = game._get_lowest_empty_row(col, game.board)
            if row != -1 and self._is_winning_move(game, row, col, opponent):
                return col
        
        # 3. Create a threat (3-in-a-row)
        for col in valid_actions:
            row = game._get_lowest_empty_row(col, game.board)
            if row != -1 and self._creates_threat(game, row, col, current_player):
                return col
        
        # 4. Block opponent's threat
        for col in valid_actions:
            row = game._get_lowest_empty_row(col, game.board)
            if row != -1 and self._creates_threat(game, row, col, opponent):
                return col
        
        return None
    
    def _is_winning_move(self, game, row, col, player):
        """Check if placing piece at (row, col) wins the game"""
        # Temporarily place the piece
        original = game.board[row][col]
        game.board[row][col] = player
        
        # Check if this wins
        wins = game._check_win(row, col)
        
        # Restore original state
        game.board[row][col] = original
        
        return wins
    
    def _creates_threat(self, game, row, col, player):
        """Check if move creates 3-in-a-row (threat to win next turn)"""
        # Temporarily place the piece
        original = game.board[row][col]
        game.board[row][col] = player
        
        # Check all directions for 3-in-a-row
        threat = False
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        
        for dr, dc in directions:
            count = 1
            
            # Count in positive direction
            r, c = row + dr, col + dc
            while (0 <= r < game.rows and 0 <= c < game.cols and 
                   game.board[r][c] == player):
                count += 1
                r += dr
                c += dc
            
            # Count in negative direction
            r, c = row - dr, col - dc
            while (0 <= r < game.rows and 0 <= c < game.cols and 
                   game.board[r][c] == player):
                count += 1
                r -= dr
                c -= dc
            
            if count >= 3:
                threat = True
                break
        
        # Restore original state
        game.board[row][col] = original
        
        return threat
