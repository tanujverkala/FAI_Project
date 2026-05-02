import os
import json
import numpy as np
from tqdm import tqdm
from games.sos_game import SOSGame
from games.connect4_game import Connect4Game
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.monte_carlo import MonteCarloAgent
from agents.dqn import DQNAgent

# Create models directory if it doesn't exist
os.makedirs('backend/models', exist_ok=True)
os.makedirs('backend/training_logs', exist_ok=True)

def train_q_learning(game_class, game_name, episodes=5000):
    """Train Q-Learning agent"""
    print(f"\n{'='*60}")
    print(f"Training Q-Learning on {game_name}")
    print(f"{'='*60}")
    
    agent = QLearningAgent()
    game = game_class()
    
    for episode in tqdm(range(episodes), desc=f"Q-Learning {game_name}"):
        state = game.reset()
        total_reward = 0
        done = False
        
        while not done:
            valid_actions = game.get_valid_actions()
            if not valid_actions:
                break
            
            action = agent.get_action(state, valid_actions)
            next_state, reward, done, info = game.make_move(action)
            
            next_valid_actions = game.get_valid_actions()
            agent.update(state, action, reward, next_state, next_valid_actions, done)
            
            state = next_state
            total_reward += reward
        
        agent.decay_epsilon()
        
        # Log statistics
        if episode % 100 == 0:
            agent.training_stats['episodes'].append(episode)
            agent.training_stats['rewards'].append(total_reward)
            agent.training_stats['epsilon'].append(agent.epsilon)
            winner = game.get_winner()
            agent.training_stats['wins'].append(1 if winner == 1 else 0)
    
    # Save model
    model_path = f'backend/models/qlearning_{game_name.lower()}.pkl'
    agent.save(model_path)
    print(f"✓ Q-Learning model saved to {model_path}")
    
    return agent

def train_sarsa(game_class, game_name, episodes=5000):
    """Train SARSA agent"""
    print(f"\n{'='*60}")
    print(f"Training SARSA on {game_name}")
    print(f"{'='*60}")
    
    agent = SarsaAgent()
    game = game_class()
    
    for episode in tqdm(range(episodes), desc=f"SARSA {game_name}"):
        state = game.reset()
        valid_actions = game.get_valid_actions()
        action = agent.get_action(state, valid_actions)
        
        total_reward = 0
        done = False
        
        while not done:
            next_state, reward, done, info = game.make_move(action)
            
            next_valid_actions = game.get_valid_actions()
            if not done and next_valid_actions:
                next_action = agent.get_action(next_state, next_valid_actions)
            else:
                next_action = None
            
            agent.update(state, action, reward, next_state, next_action, done)
            
            state = next_state
            action = next_action
            total_reward += reward
            
            if not next_valid_actions:
                break
        
        agent.decay_epsilon()
        
        # Log statistics
        if episode % 100 == 0:
            agent.training_stats['episodes'].append(episode)
            agent.training_stats['rewards'].append(total_reward)
            agent.training_stats['epsilon'].append(agent.epsilon)
            winner = game.get_winner()
            agent.training_stats['wins'].append(1 if winner == 1 else 0)
    
    # Save model
    model_path = f'backend/models/sarsa_{game_name.lower()}.pkl'
    agent.save(model_path)
    print(f"✓ SARSA model saved to {model_path}")
    
    return agent

def train_monte_carlo(game_class, game_name, episodes=5000):
    """Train Monte Carlo agent"""
    print(f"\n{'='*60}")
    print(f"Training Monte Carlo on {game_name}")
    print(f"{'='*60}")
    
    agent = MonteCarloAgent()
    game = game_class()
    
    for episode in tqdm(range(episodes), desc=f"Monte Carlo {game_name}"):
        state = game.reset()
        episode_history = []
        total_reward = 0
        done = False
        
        while not done:
            valid_actions = game.get_valid_actions()
            if not valid_actions:
                break
            
            action = agent.get_action(state, valid_actions)
            next_state, reward, done, info = game.make_move(action)
            
            episode_history.append((state, action, reward))
            
            state = next_state
            total_reward += reward
        
        # Update Q-values based on complete episode
        agent.update_episode(episode_history)
        agent.decay_epsilon()
        
        # Log statistics
        if episode % 100 == 0:
            agent.training_stats['episodes'].append(episode)
            agent.training_stats['rewards'].append(total_reward)
            agent.training_stats['epsilon'].append(agent.epsilon)
            winner = game.get_winner()
            agent.training_stats['wins'].append(1 if winner == 1 else 0)
    
    # Save model
    model_path = f'backend/models/montecarlo_{game_name.lower()}.pkl'
    agent.save(model_path)
    print(f"✓ Monte Carlo model saved to {model_path}")
    
    return agent

def train_dqn(game_class, game_name, episodes=2000):
    """Train DQN agent"""
    print(f"\n{'='*60}")
    print(f"Training DQN on {game_name}")
    print(f"{'='*60}")
    
    game = game_class()
    
    # Determine state and action sizes
    if game_name == "SOS":
        state_size = game.size * game.size
        action_size = game.size * game.size * 2  # position * 2 letters
    else:  # Connect4
        state_size = game.rows * game.cols
        action_size = game.cols
    
    agent = DQNAgent(state_size, action_size)
    
    for episode in tqdm(range(episodes), desc=f"DQN {game_name}"):
        state = game.reset()
        total_reward = 0
        total_loss = 0
        done = False
        steps = 0
        
        while not done:
            valid_actions = game.get_valid_actions()
            if not valid_actions:
                break
            
            action = agent.get_action(state, valid_actions)
            next_state, reward, done, info = game.make_move(action)
            
            next_valid_actions = game.get_valid_actions()
            agent.remember(state, action, reward, next_state, next_valid_actions, done)
            
            # Train on batch
            if len(agent.memory) >= agent.batch_size:
                loss = agent.replay()
                total_loss += loss
                steps += 1
            
            state = next_state
            total_reward += reward
        
        agent.decay_epsilon()
        
        # Update target network periodically
        if episode % 10 == 0:
            agent.update_target_network()
        
        # Log statistics
        if episode % 50 == 0:
            agent.training_stats['episodes'].append(episode)
            agent.training_stats['rewards'].append(total_reward)
            agent.training_stats['epsilon'].append(agent.epsilon)
            winner = game.get_winner()
            agent.training_stats['wins'].append(1 if winner == 1 else 0)
            avg_loss = total_loss / max(steps, 1)
            agent.training_stats['loss'].append(avg_loss)
    
    # Save model
    model_path = f'backend/models/dqn_{game_name.lower()}.pth'
    agent.save(model_path)
    print(f"✓ DQN model saved to {model_path}")
    
    return agent

def save_training_stats(agents_stats, game_name):
    """Save training statistics to JSON"""
    stats = {}
    for agent_name, agent in agents_stats.items():
        stats[agent_name] = agent.training_stats
    
    stats_path = f'backend/training_logs/{game_name.lower()}_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"✓ Training statistics saved to {stats_path}")

def main():
    print("\n" + "="*60)
    print("RL AGENTS TRAINING - SOS AND CONNECT4")
    print("="*60)
    
    # Train on SOS
    print("\n" + "="*60)
    print("TRAINING ON SOS GAME")
    print("="*60)
    
    sos_agents = {}
    sos_agents['Q-Learning'] = train_q_learning(SOSGame, "SOS", episodes=5000)
    sos_agents['SARSA'] = train_sarsa(SOSGame, "SOS", episodes=5000)
    sos_agents['Monte Carlo'] = train_monte_carlo(SOSGame, "SOS", episodes=5000)
    sos_agents['DQN'] = train_dqn(SOSGame, "SOS", episodes=2000)
    
    save_training_stats(sos_agents, "SOS")
    
    # Train on Connect4
    print("\n" + "="*60)
    print("TRAINING ON CONNECT4 GAME")
    print("="*60)
    
    connect4_agents = {}
    connect4_agents['Q-Learning'] = train_q_learning(Connect4Game, "Connect4", episodes=5000)
    connect4_agents['SARSA'] = train_sarsa(Connect4Game, "Connect4", episodes=5000)
    connect4_agents['Monte Carlo'] = train_monte_carlo(Connect4Game, "Connect4", episodes=5000)
    connect4_agents['DQN'] = train_dqn(Connect4Game, "Connect4", episodes=2000)
    
    save_training_stats(connect4_agents, "Connect4")
    
    print("\n" + "="*60)
    print("✓ ALL TRAINING COMPLETE!")
    print("="*60)
    print("\nModels saved in backend/models/")
    print("Statistics saved in backend/training_logs/")

if __name__ == "__main__":
    main()
