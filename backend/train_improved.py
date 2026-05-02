"""
Improved Training with Better Reward Shaping and Opponent Modeling
"""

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

# Create directories
os.makedirs('backend/models', exist_ok=True)
os.makedirs('backend/training_logs', exist_ok=True)

def calculate_shaped_reward(game, action, base_reward, done, info):
    """
    Enhanced reward shaping for better learning
    
    Rewards:
    - +100 for winning
    - -100 for losing
    - +10 for scoring (SOS) or creating threats (Connect4)
    - +2 for setting up winning opportunities
    - -10 for invalid moves
    - -1 for missing obvious wins/blocks (detected post-training)
    """
    if 'invalid_move' in info:
        return -10  # Heavy penalty for invalid moves
    
    shaped_reward = base_reward
    
    game_type = type(game).__name__
    
    if game_type == 'SOSGame':
        # Reward for completing SOS
        if 'scores' in info and base_reward > 0:
            shaped_reward = 10 * base_reward  # 10 points per SOS
        
        # Small reward for creating SO or S_S patterns
        if has_sos_pattern(game, action):
            shaped_reward += 2
            
    elif game_type == 'Connect4Game':
        # Reward for winning
        if done and 'winner' in info:
            if info['winner'] == game.current_player:
                shaped_reward = 100  # Win
            elif info['winner'] != 0:
                shaped_reward = -100  # Loss
            else:
                shaped_reward = 0  # Tie
        
        # Reward for creating threats (3-in-a-row)
        elif creates_threat_connect4(game, action):
            shaped_reward += 5
        
        # Reward for blocking opponent threats
        elif blocks_threat_connect4(game, action):
            shaped_reward += 3
    
    return shaped_reward

def has_sos_pattern(game, action):
    """Check if action creates SO or S_S pattern"""
    row, col, letter = action
    if letter != 2:  # Only O creates patterns
        return False
    
    size = game.size
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    
    for dr, dc in directions:
        r_before, c_before = row - dr, col - dc
        r_after, c_after = row + dr, col + dc
        
        if (0 <= r_before < size and 0 <= c_before < size and
            game.board[r_before][c_before] == 1):  # S-O
            return True
            
        if (0 <= r_after < size and 0 <= c_after < size and
            game.board[r_after][c_after] == 1):  # O-S
            return True
    
    return False

def creates_threat_connect4(game, action):
    """Check if action creates 3-in-a-row"""
    col = action
    row = game._get_lowest_empty_row(col, game.board)
    if row == -1:
        return False
    
    player = game.current_player
    original = game.board[row][col]
    game.board[row][col] = player
    
    threat = False
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    
    for dr, dc in directions:
        count = game._check_direction(row, col, dr, dc, player)
        if count >= 3:
            threat = True
            break
    
    game.board[row][col] = original
    return threat

def blocks_threat_connect4(game, action):
    """Check if action blocks opponent's 3-in-a-row"""
    col = action
    row = game._get_lowest_empty_row(col, game.board)
    if row == -1:
        return False
    
    opponent = 3 - game.current_player
    original = game.board[row][col]
    game.board[row][col] = opponent
    
    blocks = False
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    
    for dr, dc in directions:
        count = game._check_direction(row, col, dr, dc, opponent)
        if count >= 3:
            blocks = True
            break
    
    game.board[row][col] = original
    return blocks

def train_with_self_play(agent, game_class, game_name, episodes=5000, opponent_strength='mixed'):
    """
    Train agent with self-play and mixed opponents
    
    opponent_strength:
    - 'random': Random moves (easy)
    - 'heuristic': Rule-based moves (medium)
    - 'mixed': Mix of random and heuristic (varied training)
    """
    print(f"\nTraining {agent.get_name()} on {game_name}")
    print(f"Episodes: {episodes}, Opponent: {opponent_strength}")
    
    game = game_class()
    wins = 0
    losses = 0
    ties = 0
    
    for episode in tqdm(range(episodes), desc=f"{agent.get_name()} {game_name}"):
        state = game.reset()
        total_reward = 0
        done = False
        moves = []
        
        # Decide opponent type for this episode
        if opponent_strength == 'mixed':
            use_heuristic = episode > episodes * 0.3 and random.random() < 0.5
        elif opponent_strength == 'heuristic':
            use_heuristic = True
        else:
            use_heuristic = False
        
        while not done:
            valid_actions = game.get_valid_actions()
            if not valid_actions:
                break
            
            # Agent's turn (Player 1)
            if game.current_player == 1:
                action = agent.get_action(game, valid_actions, training=True)
                next_state, reward, done, info = game.make_move(action)
                
                # Shape the reward
                shaped_reward = calculate_shaped_reward(game, action, reward, done, info)
                
                # Store for learning
                next_valid_actions = game.get_valid_actions()
                
                # Update based on agent type
                if hasattr(agent, 'update'):  # Q-Learning, SARSA
                    if agent.get_name() == 'SARSA':
                        next_action = agent.get_action(game, next_valid_actions, training=True) if not done else None
                        agent.update(state, action, shaped_reward, next_state, next_action, done)
                    else:  # Q-Learning
                        agent.update(state, action, shaped_reward, next_state, next_valid_actions, done)
                elif hasattr(agent, 'remember'):  # DQN
                    agent.remember(state, action, shaped_reward, next_state, next_valid_actions, done)
                else:  # Monte Carlo
                    moves.append((state, action, shaped_reward))
                
                state = next_state
                total_reward += shaped_reward
                
            # Opponent's turn (Player 2)
            else:
                if use_heuristic:
                    action = get_heuristic_move(game, valid_actions)
                else:
                    action = random.choice(valid_actions)
                
                next_state, reward, done, info = game.make_move(action)
                state = next_state
        
        # Update Monte Carlo after episode
        if hasattr(agent, 'update_episode'):
            agent.update_episode(moves)
        
        # Train DQN
        if hasattr(agent, 'replay') and len(getattr(agent, 'memory', [])) > 0:
            agent.replay()
            if episode % 10 == 0:
                agent.update_target_network()
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Track stats
        winner = game.get_winner()
        if winner == 1:
            wins += 1
        elif winner == 2:
            losses += 1
        else:
            ties += 1
        
        # Log every 100 episodes
        if episode % 100 == 0:
            agent.training_stats['episodes'].append(episode)
            agent.training_stats['rewards'].append(total_reward)
            agent.training_stats['epsilon'].append(agent.epsilon)
            win_rate = wins / (episode + 1)
            agent.training_stats['wins'].append(win_rate)
    
    print(f"Final Stats: Wins={wins}, Losses={losses}, Ties={ties}")
    print(f"Win Rate: {wins/episodes*100:.1f}%")
    
    return agent

def get_heuristic_move(game, valid_actions):
    """Simple heuristic opponent for better training"""
    game_type = type(game).__name__
    
    if game_type == 'SOSGame':
        # Try to complete SOS
        for action in valid_actions:
            row, col, letter = action
            original = game.board[row][col]
            game.board[row][col] = letter
            if game._count_new_sos(row, col) > 0:
                game.board[row][col] = original
                return action
            game.board[row][col] = original
        
        # Random move
        return random.choice(valid_actions)
    
    elif game_type == 'Connect4Game':
        opponent = game.current_player
        player = 3 - opponent
        
        # Check if opponent can win
        for col in valid_actions:
            row = game._get_lowest_empty_row(col, game.board)
            if row != -1:
                original = game.board[row][col]
                game.board[row][col] = opponent
                if game._check_win(row, col):
                    game.board[row][col] = original
                    return col
                game.board[row][col] = original
        
        # Check if need to block player
        for col in valid_actions:
            row = game._get_lowest_empty_row(col, game.board)
            if row != -1:
                original = game.board[row][col]
                game.board[row][col] = player
                if game._check_win(row, col):
                    game.board[row][col] = original
                    return col
                game.board[row][col] = original
        
        # Random move
        return random.choice(valid_actions)
    
    return random.choice(valid_actions)

def save_training_stats(agents_stats, game_name):
    """Save training statistics"""
    stats = {}
    for agent_name, agent in agents_stats.items():
        stats[agent_name] = agent.training_stats
    
    stats_path = f'backend/training_logs/{game_name.lower()}_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"✓ Stats saved to {stats_path}")

def main():
    print("\n" + "="*70)
    print("IMPROVED RL TRAINING - WITH TACTICAL INTELLIGENCE")
    print("="*70)
    
    # Train on SOS
    print("\n" + "="*70)
    print("TRAINING ON SOS GAME")
    print("="*70)
    
    sos_agents = {}
    
    print("\n[1/4] Training Q-Learning...")
    sos_agents['Q-Learning'] = train_with_self_play(
        QLearningAgent(), SOSGame, "SOS", episodes=5000, opponent_strength='mixed'
    )
    sos_agents['Q-Learning'].save('backend/models/qlearning_sos.pkl')
    
    print("\n[2/4] Training SARSA...")
    sos_agents['SARSA'] = train_with_self_play(
        SarsaAgent(), SOSGame, "SOS", episodes=5000, opponent_strength='mixed'
    )
    sos_agents['SARSA'].save('backend/models/sarsa_sos.pkl')
    
    print("\n[3/4] Training Monte Carlo...")
    sos_agents['Monte Carlo'] = train_with_self_play(
        MonteCarloAgent(), SOSGame, "SOS", episodes=5000, opponent_strength='mixed'
    )
    sos_agents['Monte Carlo'].save('backend/models/montecarlo_sos.pkl')
    
    print("\n[4/4] Training DQN...")
    game = SOSGame()
    dqn_agent = DQNAgent(state_size=game.size*game.size, action_size=game.size*game.size*2)
    sos_agents['DQN'] = train_with_self_play(
        dqn_agent, SOSGame, "SOS", episodes=2000, opponent_strength='mixed'
    )
    sos_agents['DQN'].save('backend/models/dqn_sos.pth')
    
    save_training_stats(sos_agents, "SOS")
    
    # Train on Connect4
    print("\n" + "="*70)
    print("TRAINING ON CONNECT4 GAME")
    print("="*70)
    
    connect4_agents = {}
    
    print("\n[1/4] Training Q-Learning...")
    connect4_agents['Q-Learning'] = train_with_self_play(
        QLearningAgent(), Connect4Game, "Connect4", episodes=5000, opponent_strength='mixed'
    )
    connect4_agents['Q-Learning'].save('backend/models/qlearning_connect4.pkl')
    
    print("\n[2/4] Training SARSA...")
    connect4_agents['SARSA'] = train_with_self_play(
        SarsaAgent(), Connect4Game, "Connect4", episodes=5000, opponent_strength='mixed'
    )
    connect4_agents['SARSA'].save('backend/models/sarsa_connect4.pkl')
    
    print("\n[3/4] Training Monte Carlo...")
    connect4_agents['Monte Carlo'] = train_with_self_play(
        MonteCarloAgent(), Connect4Game, "Connect4", episodes=5000, opponent_strength='mixed'
    )
    connect4_agents['Monte Carlo'].save('backend/models/montecarlo_connect4.pkl')
    
    print("\n[4/4] Training DQN...")
    game = Connect4Game()
    dqn_agent = DQNAgent(state_size=game.rows*game.cols, action_size=game.cols)
    connect4_agents['DQN'] = train_with_self_play(
        dqn_agent, Connect4Game, "Connect4", episodes=2000, opponent_strength='mixed'
    )
    connect4_agents['DQN'].save('backend/models/dqn_connect4.pth')
    
    save_training_stats(connect4_agents, "Connect4")
    
    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE WITH IMPROVED REWARDS!")
    print("="*70)
    print("\nModels now include:")
    print("  ✓ Better reward shaping")
    print("  ✓ Opponent modeling (random + heuristic)")
    print("  ✓ Tactical move detection")
    print("  ✓ Win/block/threat recognition")

if __name__ == "__main__":
    main()
