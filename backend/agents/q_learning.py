import numpy as np
import pickle
import random
from collections import defaultdict
from .base_agent import TacticalAgent

class QLearningAgent(TacticalAgent):
    """
    Q-Learning Agent with Tactical Intelligence
    
    Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]
    
    Combines RL learning with rule-based tactical moves for better gameplay
    """
    
    def __init__(self, learning_rate=0.1, discount_factor=0.95, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        super().__init__()
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.q_table = defaultdict(lambda: defaultdict(float))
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
    
    def update(self, state, action, reward, next_state, next_valid_actions, done):
        """
        Update Q-value using Q-learning update rule
        """
        state_key = self._state_to_key(state)
        action_key = self._action_to_key(action)
        next_state_key = self._state_to_key(next_state)
        
        # Current Q-value
        current_q = self.q_table[state_key][action_key]
        
        # Maximum Q-value for next state
        if done or not next_valid_actions:
            max_next_q = 0
        else:
            max_next_q = max([self.q_table[next_state_key][self._action_to_key(a)] 
                            for a in next_valid_actions])
        
        # Q-learning update
        new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)
        self.q_table[state_key][action_key] = new_q
    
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
            'lr': self.lr,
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
        self.lr = data['lr']
        self.gamma = data['gamma']
        self.epsilon = data['epsilon']
        self.training_stats = data.get('training_stats', {
            'episodes': [], 'rewards': [], 'epsilon': [], 'wins': []
        })
    
    def get_name(self):
        return "Q-Learning"
