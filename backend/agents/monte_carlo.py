import numpy as np
import pickle
import random
from collections import defaultdict
from .base_agent import TacticalAgent

class MonteCarloAgent(TacticalAgent):
    """
    Monte Carlo Agent with Tactical Intelligence (Episode-based Learning)
    
    Updates Q-values based on complete episode returns
    """
    
    def __init__(self, discount_factor=0.95, epsilon=1.0, 
                 epsilon_decay=0.995, epsilon_min=0.01):
        super().__init__()
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.returns = defaultdict(lambda: defaultdict(list))
        self.training_stats = {
            'episodes': [],
            'rewards': [],
            'epsilon': [],
            'wins': []
        }
    
    def get_rl_action(self, state, valid_actions, training=True):
        """
        Choose action using epsilon-greedy policy
        """
        if training and random.random() < self.epsilon:
            # Explore: random action
            return random.choice(valid_actions)
        else:
            # Exploit: best known action
            state_key = self._state_to_key(state)
            action_values = {action: self.q_table[state_key][self._action_to_key(action)]
                           for action in valid_actions}
            max_value = max(action_values.values()) if action_values else 0
            best_actions = [action for action, value in action_values.items()
                          if value == max_value]
            return random.choice(best_actions)
    
    def update_episode(self, episode):
        """
        Update Q-values based on complete episode
        episode: list of (state, action, reward) tuples
        """
        # Calculate returns for each step
        G = 0
        visited = set()
        
        # Process episode in reverse order
        for t in range(len(episode) - 1, -1, -1):
            state, action, reward = episode[t]
            state_key = self._state_to_key(state)
            action_key = self._action_to_key(action)
            
            # Update return
            G = reward + self.gamma * G
            
            # First-visit MC: only update if this state-action pair hasn't been seen
            pair = (state_key, action_key)
            if pair not in visited:
                visited.add(pair)
                
                # Append return
                self.returns[state_key][action_key].append(G)
                
                # Update Q-value as average of returns
                self.q_table[state_key][action_key] = np.mean(
                    self.returns[state_key][action_key]
                )
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def _state_to_key(self, state):
        """Convert state to hashable key"""
        if isinstance(state, bytes):
            return state
        return str(state)
    
    def _action_to_key(self, action):
        """Convert action to hashable key"""
        return str(action)
    
    def save(self, filepath):
        """Save agent to file"""
        data = {
            'q_table': dict(self.q_table),
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'training_stats': self.training_stats
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, filepath):
        """Load agent from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: defaultdict(float), data['q_table'])
        self.gamma = data['gamma']
        self.epsilon = data['epsilon']
        self.training_stats = data.get('training_stats', {
            'episodes': [], 'rewards': [], 'epsilon': [], 'wins': []
        })
    
    def get_name(self):
        return "Monte Carlo"
