"""
Enhanced SOS RL Training with Tactical Intelligence

Training Strategy:
1. Pure RL during training (no tactical overrides)
2. Shaped rewards for tactical awareness
3. Mixed opponent training (random + heuristic)
4. Gradual epsilon decay
5. Evaluation with tactical intelligence enabled

Expected Performance:
- Win rate ≥ 70% in self-play
- 100% correct reaction to immediate win/block opportunities
- Strong long-term strategic play from RL learning
"""

import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

import sys
sys.path.append(str(Path(__file__).parent))

from games.sos_game_enhanced import SOSGameEnhanced
from agents.tactical_sos_agent import RandomSOSAgent, HeuristicSOSAgent


def train_sos_agent(agent, num_episodes=10000, board_size=5, 
                     opponent_mix=0.3, save_path=None, verbose=True):
    """
    Train an SOS agent with enhanced reward shaping
    
    Args:
        agent: RL agent to train (must inherit from TacticalSOSAgent)
        num_episodes: number of training episodes
        board_size: size of the game board
        opponent_mix: ratio of heuristic opponents (0.0 = all random, 1.0 = all heuristic)
        save_path: path to save trained model
        verbose: whether to show progress
    
    Returns:
        training_stats: dict with training metrics
    """
    # Create opponent pool
    random_opponent = RandomSOSAgent(enable_tactics=False)
    heuristic_opponent = HeuristicSOSAgent(board_size)
    
    # Training statistics
    stats = {
        'episode_rewards': [],
        'episode_lengths': [],
        'win_rate': [],
        'tactical_correctness': [],
        'sos_formed_per_game': [],
        'epsilon_values': []
    }
    
    # Set agent to training mode (pure RL, no tactical overrides)
    agent.set_training_mode(True)
    
    # Training loop
    epsilon_start = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.9995
    epsilon = epsilon_start
    
    eval_frequency = 500  # Evaluate every N episodes
    
    iterator = tqdm(range(num_episodes)) if verbose else range(num_episodes)
    
    for episode in iterator:
        game = SOSGameEnhanced(board_size)
        state = game.reset()
        
        # Select opponent
        opponent = heuristic_opponent if np.random.rand() < opponent_mix else random_opponent
        
        episode_reward = 0
        episode_length = 0
        agent_sos_count = 0
        tactical_decisions = {'correct': 0, 'total': 0}
        
        while not game.game_over:
            valid_actions = game.get_valid_actions()
            if not valid_actions:
                break
            
            current_player = game.current_player
            
            # Agent's turn (player 1)
            if current_player == 1:
                # Get action from agent
                action = agent.get_rl_action(state, valid_actions, epsilon)
                
                # Check if agent should have taken tactical move
                tactical_move = game.get_tactical_move()
                if tactical_move is not None:
                    tactical_decisions['total'] += 1
                    if action == tactical_move:
                        tactical_decisions['correct'] += 1
                
                # Execute action
                reward, done, info = game.make_move(*action, track_missed_blocks=True)
                next_state = game.get_state()
                
                # Track SOS formations
                if info['sos_formed'] > 0:
                    agent_sos_count += info['sos_formed']
                
                # Update agent
                if hasattr(agent, 'update'):
                    agent.update(state, action, reward, next_state, done)
                
                episode_reward += reward
                state = next_state
            
            # Opponent's turn (player 2)
            else:
                action = opponent.get_rl_action(state, valid_actions, epsilon=0)
                reward, done, info = game.make_move(*action, track_missed_blocks=False)
                state = game.get_state()
            
            episode_length += 1
            
            # Safety check for infinite games
            if episode_length > 200:
                break
        
        # Record statistics
        stats['episode_rewards'].append(episode_reward)
        stats['episode_lengths'].append(episode_length)
        stats['sos_formed_per_game'].append(agent_sos_count)
        stats['epsilon_values'].append(epsilon)
        
        # Calculate tactical correctness
        if tactical_decisions['total'] > 0:
            correctness = tactical_decisions['correct'] / tactical_decisions['total']
            stats['tactical_correctness'].append(correctness)
        
        # Evaluate agent periodically
        if (episode + 1) % eval_frequency == 0:
            agent.set_training_mode(False)  # Enable tactics for evaluation
            win_rate = evaluate_agent(agent, board_size, num_games=100, verbose=False)
            stats['win_rate'].append(win_rate)
            agent.set_training_mode(True)  # Back to training mode
            
            if verbose:
                avg_reward = np.mean(stats['episode_rewards'][-eval_frequency:])
                avg_tactical = np.mean(stats['tactical_correctness'][-eval_frequency:]) if stats['tactical_correctness'] else 0
                iterator.set_postfix({
                    'eps': f'{epsilon:.3f}',
                    'reward': f'{avg_reward:.2f}',
                    'win_rate': f'{win_rate:.1%}',
                    'tactical': f'{avg_tactical:.1%}'
                })
        
        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
    
    # Final evaluation
    agent.set_training_mode(False)
    final_win_rate = evaluate_agent(agent, board_size, num_games=1000, verbose=verbose)
    stats['final_win_rate'] = final_win_rate
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Final Win Rate: {final_win_rate:.1%}")
        print(f"Expected: ≥ 70%")
        print(f"Status: {'✓ PASS' if final_win_rate >= 0.70 else '✗ FAIL'}")
        print(f"{'='*60}\n")
    
    # Save model
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump({
                'agent': agent,
                'stats': stats,
                'board_size': board_size
            }, f)
        
        if verbose:
            print(f"Model saved to {save_path}")
    
    return stats


def evaluate_agent(agent, board_size=5, num_games=1000, verbose=True):
    """
    Evaluate agent performance
    
    Args:
        agent: trained agent to evaluate
        board_size: size of game board
        num_games: number of evaluation games
        verbose: whether to print results
    
    Returns:
        win_rate: fraction of games won
    """
    random_opponent = RandomSOSAgent(enable_tactics=False)
    
    wins = 0
    losses = 0
    ties = 0
    
    tactical_stats = {
        'immediate_wins_taken': 0,
        'immediate_wins_available': 0,
        'blocks_made': 0,
        'blocks_needed': 0
    }
    
    for _ in range(num_games):
        game = SOSGameEnhanced(board_size)
        state = game.reset()
        
        while not game.game_over:
            valid_actions = game.get_valid_actions()
            if not valid_actions:
                break
            
            current_player = game.current_player
            
            if current_player == 1:
                # Check for tactical opportunities
                tactical_move = game.get_tactical_move()
                if tactical_move is not None:
                    win_moves = game.get_immediate_win_moves(1)
                    if win_moves:
                        tactical_stats['immediate_wins_available'] += 1
                    
                    block_moves = game.get_immediate_win_moves(2)
                    if block_moves:
                        tactical_stats['blocks_needed'] += 1
                
                # Agent action
                action = agent.get_action(game, valid_actions, epsilon=0)
                reward, done, info = game.make_move(*action, track_missed_blocks=False)
                
                # Track tactical execution
                if info['sos_formed'] > 0:
                    tactical_stats['immediate_wins_taken'] += 1
                if info['blocked_opponent']:
                    tactical_stats['blocks_made'] += 1
                
                state = game.get_state()
            else:
                action = random_opponent.get_rl_action(state, valid_actions, epsilon=0)
                game.make_move(*action, track_missed_blocks=False)
                state = game.get_state()
        
        # Determine winner
        if game.scores[1] > game.scores[2]:
            wins += 1
        elif game.scores[1] < game.scores[2]:
            losses += 1
        else:
            ties += 1
    
    win_rate = wins / num_games
    
    if verbose:
        print(f"\nEvaluation Results ({num_games} games):")
        print(f"Win Rate: {win_rate:.1%}")
        print(f"Wins: {wins}, Losses: {losses}, Ties: {ties}")
        
        if tactical_stats['immediate_wins_available'] > 0:
            win_accuracy = tactical_stats['immediate_wins_taken'] / tactical_stats['immediate_wins_available']
            print(f"Immediate Win Accuracy: {win_accuracy:.1%}")
        
        if tactical_stats['blocks_needed'] > 0:
            block_accuracy = tactical_stats['blocks_made'] / tactical_stats['blocks_needed']
            print(f"Block Accuracy: {block_accuracy:.1%}")
    
    return win_rate


def plot_training_stats(stats, save_path=None):
    """Plot training statistics"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Episode rewards
    axes[0, 0].plot(stats['episode_rewards'], alpha=0.3)
    window = min(100, len(stats['episode_rewards']) // 10)
    if window > 0:
        smoothed = np.convolve(stats['episode_rewards'], np.ones(window)/window, mode='valid')
        axes[0, 0].plot(smoothed, linewidth=2)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Training Rewards')
    axes[0, 0].grid(True)
    
    # Win rate over time
    if stats['win_rate']:
        axes[0, 1].plot(stats['win_rate'], marker='o', linewidth=2)
        axes[0, 1].axhline(y=0.7, color='r', linestyle='--', label='Target (70%)')
        axes[0, 1].set_xlabel('Evaluation Point')
        axes[0, 1].set_ylabel('Win Rate')
        axes[0, 1].set_title('Win Rate vs Random Opponent')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
    
    # Tactical correctness
    if stats['tactical_correctness']:
        axes[1, 0].plot(stats['tactical_correctness'], alpha=0.5)
        window = min(50, len(stats['tactical_correctness']) // 10)
        if window > 0:
            smoothed = np.convolve(stats['tactical_correctness'], np.ones(window)/window, mode='valid')
            axes[1, 0].plot(smoothed, linewidth=2)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Tactical Correctness')
        axes[1, 0].set_title('Tactical Decision Accuracy')
        axes[1, 0].grid(True)
    
    # Epsilon decay
    axes[1, 1].plot(stats['epsilon_values'])
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Epsilon')
    axes[1, 1].set_title('Exploration Rate Decay')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training plot saved to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    print("SOS RL Training Script")
    print("="*60)
    print("\nThis script requires an RL agent implementation.")
    print("Import your agent class and run:")
    print("\n  from agents.q_learning_sos import QLearningSOSAgent")
    print("  agent = QLearningSOSAgent()")
    print("  stats = train_sos_agent(agent, num_episodes=10000)")
    print("\n" + "="*60)
