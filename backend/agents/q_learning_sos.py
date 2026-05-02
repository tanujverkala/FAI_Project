"""
Q-Learning Agent for SOS Game with Tactical Intelligence

Q-Learning: Off-policy TD control algorithm
- Updates Q-values using max future reward (greedy)
- Learns optimal policy while following ε-greedy policy
- Best for deterministic environments
"""

import numpy as np
import pickle
from collections import defaultdict
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from agents.tactical_sos_agent import TacticalSOSAgent


class QLearningSOSAgent(TacticalSOSAgent):
    """
    Q-Learning agent for SOS game
    
    Features:
    - Tabular Q-learning with state-action value function
    - ε-greedy exploration during training
    - Tactical intelligence overlay during inference
    """
    
    def __init__(self, learning_rate=0.1, discount_factor=0.95, enable_tactics=True):
        super().__init__(name="Q-Learning", enable_tactics=enable_tactics)
        
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # Statistics
        self.total_updates = 0
        self.q_value_changes = []
    
    def _state_to_key(self, state):
        """Convert state array to hashable key"""
        if isinstance(state, np.ndarray):
            return state.tobytes()
        return str(state)
    
    def _action_to_key(self, action):
        """Convert action tuple to hashable key"""
        return str(action)
    
    def get_q_value(self, state, action):
        """Get Q-value for state-action pair"""
        state_key = self._state_to_key(state)
        action_key = self._action_to_key(action)
        return self.q_table[state_key][action_key]
    
    def set_q_value(self, state, action, value):
        """Set Q-value for state-action pair"""
        state_key = self._state_to_key(state)
        action_key = self._action_to_key(action)
        self.q_table[state_key][action_key] = value
    
    def get_rl_action(self, state, valid_actions, epsilon=0):
        """
        Select action using ε-greedy policy
        
        Args:
            state: current game state
            valid_actions: list of valid actions
            epsilon: exploration rate (0 = pure exploitation)
        
        Returns:
            action: selected action
        """
        if not valid_actions:
            return None
        
        # ε-greedy exploration
        if np.random.rand() < epsilon:
            return valid_actions[np.random.randint(len(valid_actions))]
        
        # Exploitation: choose action with highest Q-value
        q_values = [(action, self.get_q_value(state, action)) for action in valid_actions]
        
        # If all Q-values are the same (e.g., unexplored state), choose randomly
        max_q = max(q_values, key=lambda x: x[1])[1]
        best_actions = [action for action, q in q_values if q == max_q]
        
        return best_actions[np.random.randint(len(best_actions))]
    
    def update(self, state, action, reward, next_state, done):
        """
        Q-Learning update rule
        
        Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
        
        Args:
            state: current state
            action: action taken
            reward: reward received
            next_state: resulting state
            done: whether episode is finished
        """
        # Current Q-value
        current_q = self.get_q_value(state, action)
        
        # Estimate of optimal future value
        if done:
            max_next_q = 0  # No future rewards
        else:
            # This is where Q-Learning differs from SARSA:
            # We use the MAX over all actions (greedy), not the action actually taken
            from games.sos_game_enhanced import SOSGameEnhanced
            
            # Create temporary game to get valid actions for next state
            # (In practice, you'd pass this from the training loop for efficiency)
            temp_game = SOSGameEnhanced()
            temp_game.board = next_state.tolist() if isinstance(next_state, np.ndarray) else next_state
            next_valid_actions = temp_game.get_valid_actions()
            
            if next_valid_actions:
                max_next_q = max(self.get_q_value(next_state, a) for a in next_valid_actions)
            else:
                max_next_q = 0
        
        # Q-Learning update
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - current_q
        new_q = current_q + self.alpha * td_error
        
        self.set_q_value(state, action, new_q)
        
        # Track statistics
        self.total_updates += 1
        self.q_value_changes.append(abs(td_error))
    
    def get_action_distribution(self, game, valid_actions):
        """Get probability distribution over actions based on Q-values"""
        if not valid_actions:
            return {}
        
        state = game.get_state()
        q_values = {action: self.get_q_value(state, action) for action in valid_actions}
        
        # Softmax distribution
        max_q = max(q_values.values())
        exp_q = {a: np.exp(q - max_q) for a, q in q_values.items()}
        sum_exp = sum(exp_q.values())
        
        return {a: exp_q[a] / sum_exp for a in valid_actions}
    
    def save(self, path):
        """Save agent to file"""
        with open(path, 'wb') as f:
            pickle.dump({
                'q_table': dict(self.q_table),
                'alpha': self.alpha,
                'gamma': self.gamma,
                'total_updates': self.total_updates
            }, f)
    
    def load(self, path):
        """Load agent from file"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.q_table = defaultdict(lambda: defaultdict(float), data['q_table'])
            self.alpha = data['alpha']
            self.gamma = data['gamma']
            self.total_updates = data.get('total_updates', 0)
    
    def get_stats(self):
        """Get agent statistics"""
        return {
            'total_states': len(self.q_table),
            'total_updates': self.total_updates,
            'avg_q_change': np.mean(self.q_value_changes[-1000:]) if self.q_value_changes else 0,
            'max_q_value': max((max(actions.values()) for actions in self.q_table.values()), default=0)
        }
