import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import pickle
from collections import deque, defaultdict
from .base_agent import TacticalAgent

class DQNetwork(nn.Module):
    """Deep Q-Network"""
    
    def __init__(self, state_size, action_size, hidden_size=128):
        super(DQNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent(TacticalAgent):
    """
    Deep Q-Network Agent with Tactical Intelligence and Experience Replay
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.001,
                 discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995,
                 epsilon_min=0.01, memory_size=10000, batch_size=64):
        super().__init__()
        self.state_size = state_size
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        
        # Experience replay memory
        self.memory = deque(maxlen=memory_size)
        
        # Q-Network and Target Network
        self.q_network = DQNetwork(state_size, action_size)
        self.target_network = DQNetwork(state_size, action_size)
        self.update_target_network()
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Action mapping for discrete action spaces
        self.action_map = {}
        self.reverse_action_map = {}
        
        self.training_stats = {
            'episodes': [],
            'rewards': [],
            'epsilon': [],
            'wins': [],
            'loss': []
        }
    
    def update_target_network(self):
        """Copy weights from Q-network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def get_rl_action(self, state, valid_actions, training=True):
        """Choose action using epsilon-greedy policy"""
        # Build action mapping if needed
        if not self.action_map or len(self.action_map) != len(valid_actions):
            self._build_action_map(valid_actions)
        
        if training and random.random() < self.epsilon:
            # Explore: random action
            return random.choice(valid_actions)
        else:
            # Exploit: best action from Q-network
            state_tensor = self._state_to_tensor(state)
            
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
            
            # Mask invalid actions
            action_mask = torch.full((self.action_size,), float('-inf'))
            for action in valid_actions:
                if action in self.action_map:
                    action_idx = self.action_map[action]
                    action_mask[action_idx] = q_values[0][action_idx]
            
            best_action_idx = torch.argmax(action_mask).item()
            return self.reverse_action_map.get(best_action_idx, valid_actions[0])
    
    def remember(self, state, action, reward, next_state, next_valid_actions, done):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, next_valid_actions, done))
    
    def replay(self):
        """Train on a batch from replay memory"""
        if len(self.memory) < self.batch_size:
            return 0
        
        # Sample batch
        batch = random.sample(self.memory, self.batch_size)
        
        total_loss = 0
        for state, action, reward, next_state, next_valid_actions, done in batch:
            state_tensor = self._state_to_tensor(state)
            next_state_tensor = self._state_to_tensor(next_state)
            
            # Current Q-value
            current_q = self.q_network(state_tensor)
            
            # Target Q-value
            with torch.no_grad():
                next_q = self.target_network(next_state_tensor)
            
            # Calculate target
            target = current_q.clone()
            action_idx = self.action_map.get(action, 0)
            
            if done:
                target[0][action_idx] = reward
            else:
                # Get max Q-value for valid actions only
                max_next_q = float('-inf')
                for valid_action in next_valid_actions:
                    if valid_action in self.action_map:
                        valid_idx = self.action_map[valid_action]
                        max_next_q = max(max_next_q, next_q[0][valid_idx].item())
                
                if max_next_q == float('-inf'):
                    max_next_q = 0
                
                target[0][action_idx] = reward + self.gamma * max_next_q
            
            # Train
            self.optimizer.zero_grad()
            loss = self.criterion(current_q, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / self.batch_size
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def _state_to_tensor(self, state):
        """Convert state to tensor"""
        if isinstance(state, bytes):
            # Convert bytes to numpy array
            state_array = np.frombuffer(state, dtype=np.int64)
        else:
            state_array = np.array(state).flatten()
        
        # Pad or truncate to state_size
        if len(state_array) < self.state_size:
            state_array = np.pad(state_array, (0, self.state_size - len(state_array)))
        else:
            state_array = state_array[:self.state_size]
        
        return torch.FloatTensor(state_array).unsqueeze(0)
    
    def _build_action_map(self, valid_actions):
        """Build mapping between actions and indices"""
        self.action_map = {action: idx for idx, action in enumerate(valid_actions)}
        self.reverse_action_map = {idx: action for action, idx in self.action_map.items()}
    
    def save(self, filepath):
        """Save agent to file"""
        data = {
            'q_network_state': self.q_network.state_dict(),
            'target_network_state': self.target_network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'state_size': self.state_size,
            'action_size': self.action_size,
            'lr': self.lr,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'training_stats': self.training_stats
        }
        torch.save(data, filepath)
    
    def load(self, filepath):
        """Load agent from file"""
        data = torch.load(filepath)
        self.q_network.load_state_dict(data['q_network_state'])
        self.target_network.load_state_dict(data['target_network_state'])
        self.optimizer.load_state_dict(data['optimizer_state'])
        self.state_size = data['state_size']
        self.action_size = data['action_size']
        self.lr = data['lr']
        self.gamma = data['gamma']
        self.epsilon = data['epsilon']
        self.training_stats = data.get('training_stats', {
            'episodes': [], 'rewards': [], 'epsilon': [], 'wins': [], 'loss': []
        })
    
    def get_name(self):
        return "DQN"
