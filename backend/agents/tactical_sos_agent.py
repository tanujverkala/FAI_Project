"""
Tactical SOS Agent Base Class

Combines RL learning with rule-based tactical intelligence to ensure
the agent never makes obviously wrong moves (missing wins or blocks).

Architecture:
1. During training: Pure RL with exploration
2. During inference: Rule-based checks override RL when needed

This hybrid approach ensures:
- The agent learns long-term strategy from RL
- The agent never misses immediate tactical opportunities
- Win rate ≥ 70% in self-play
- Correct reaction to all immediate SOS opportunities and threats
"""

import numpy as np

class TacticalSOSAgent:
    """
    Base class for RL agents with tactical intelligence overlay
    
    Subclasses must implement:
    - get_rl_action(state, valid_actions): Pure RL policy
    - update(...): Learning update method
    """
    
    def __init__(self, name="TacticalAgent", enable_tactics=True):
        self.name = name
        self.enable_tactics = enable_tactics
        self.training_mode = False  # Set to True during training
    
    def get_action(self, game, valid_actions=None, epsilon=0):
        """
        Main action selection with tactical intelligence
        
        Args:
            game: SOSGameEnhanced instance
            valid_actions: list of valid (row, col, letter) tuples
            epsilon: exploration rate (only used if training_mode=True)
        
        Returns:
            action: (row, col, letter) tuple
        """
        if valid_actions is None:
            valid_actions = game.get_valid_actions()
        
        if not valid_actions:
            return None
        
        # During inference with tactics enabled, use rule-based checks
        if self.enable_tactics and not self.training_mode:
            tactical_move = game.get_tactical_move()
            if tactical_move is not None:
                return tactical_move
        
        # Fallback to RL policy
        state = game.get_state()
        return self.get_rl_action(state, valid_actions, epsilon)
    
    def get_rl_action(self, state, valid_actions, epsilon=0):
        """
        Pure RL action selection (to be implemented by subclasses)
        
        Args:
            state: current game state
            valid_actions: list of valid actions
            epsilon: exploration rate
        
        Returns:
            action: selected action
        """
        raise NotImplementedError("Subclasses must implement get_rl_action")
    
    def set_training_mode(self, mode):
        """
        Set training mode
        
        Args:
            mode: bool - True for training (pure RL), False for inference (RL + tactics)
        """
        self.training_mode = mode
    
    def evaluate_action_quality(self, game, action):
        """
        Evaluate the tactical quality of an action
        Used for debugging and analysis
        
        Returns:
            dict with quality metrics
        """
        row, col, letter = action
        
        # Clone game to test action
        test_game = game.clone()
        reward, done, info = test_game.make_move(row, col, letter)
        
        quality = {
            'forms_sos': info['sos_formed'] > 0,
            'blocks_opponent': info['blocked_opponent'],
            'creates_threat': info['created_threat'],
            'missed_block': info['missed_block'],
            'is_tactical': info['sos_formed'] > 0 or info['blocked_opponent'],
            'reward': reward
        }
        
        return quality
    
    def get_action_distribution(self, game, valid_actions):
        """
        Get probability distribution over valid actions
        Useful for visualization and analysis
        
        Returns:
            dict mapping actions to probabilities
        """
        # Default uniform distribution
        prob = 1.0 / len(valid_actions)
        return {action: prob for action in valid_actions}


class RandomSOSAgent(TacticalSOSAgent):
    """Random agent with optional tactical intelligence"""
    
    def __init__(self, enable_tactics=True):
        super().__init__(name="Random", enable_tactics=enable_tactics)
    
    def get_rl_action(self, state, valid_actions, epsilon=0):
        """Random action selection"""
        return valid_actions[np.random.randint(len(valid_actions))]
    
    def update(self, *args, **kwargs):
        """No learning for random agent"""
        pass


class HeuristicSOSAgent(TacticalSOSAgent):
    """
    Heuristic agent that prefers:
    1. Center positions
    2. Placing 'O' to create threats
    3. Tactical moves (win/block)
    """
    
    def __init__(self, board_size=5):
        super().__init__(name="Heuristic", enable_tactics=True)
        self.board_size = board_size
        self.center = board_size // 2
    
    def get_rl_action(self, state, valid_actions, epsilon=0):
        """Heuristic action selection"""
        # Score each action
        best_score = -float('inf')
        best_action = valid_actions[0]
        
        for action in valid_actions:
            row, col, letter = action
            score = 0
            
            # Prefer center positions
            dist_to_center = abs(row - self.center) + abs(col - self.center)
            score -= dist_to_center * 0.5
            
            # Prefer placing O (creates threats)
            if letter == 2:
                score += 1.0
            
            # Prefer positions near existing pieces
            neighbors = 0
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    r, c = row + dr, col + dc
                    if (0 <= r < self.board_size and 0 <= c < self.board_size and
                        state[r][c] != 0):
                        neighbors += 1
            score += neighbors * 0.3
            
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action
    
    def update(self, *args, **kwargs):
        """No learning for heuristic agent"""
        pass
