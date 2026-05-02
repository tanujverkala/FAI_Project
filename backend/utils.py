"""
Utility functions for the RL agents project
"""

import json
import os

def load_training_stats(game_name):
    """Load training statistics from JSON file"""
    stats_path = f'backend/training_logs/{game_name.lower()}_stats.json'
    
    if os.path.exists(stats_path):
        with open(stats_path, 'r') as f:
            return json.load(f)
    return None

def get_agent_comparison(game_name):
    """Get comparison statistics for all agents on a game"""
    stats = load_training_stats(game_name)
    
    if not stats:
        return None
    
    comparison = {}
    for agent_name, agent_stats in stats.items():
        if agent_stats['episodes']:
            avg_reward = sum(agent_stats['rewards']) / len(agent_stats['rewards'])
            win_rate = sum(agent_stats['wins']) / len(agent_stats['wins']) * 100
            
            comparison[agent_name] = {
                'avg_reward': avg_reward,
                'win_rate': win_rate,
                'final_epsilon': agent_stats['epsilon'][-1] if agent_stats['epsilon'] else 0
            }
    
    return comparison

def export_stats_for_web():
    """Export training statistics in a format suitable for web visualization"""
    web_stats = {}
    
    for game_name in ['SOS', 'Connect4']:
        stats = load_training_stats(game_name)
        if stats:
            web_stats[game_name] = stats
    
    # Save to public folder for web access
    os.makedirs('public/data', exist_ok=True)
    with open('public/data/training_stats.json', 'w') as f:
        json.dump(web_stats, f, indent=2)
    
    print("✓ Stats exported to public/data/training_stats.json")

if __name__ == "__main__":
    export_stats_for_web()
