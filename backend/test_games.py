"""
Test script to verify game implementations
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from games.sos_game import SOSGame
from games.connect4_game import Connect4Game

def test_sos_game():
    print("Testing SOS Game...")
    game = SOSGame(size=5)
    
    # Test basic moves
    state = game.reset()
    print("Initial state created")
    
    valid_actions = game.get_valid_actions()
    print(f"Valid actions: {len(valid_actions)}")
    
    # Make a move
    action = (0, 0, 1)  # Place 'S' at (0, 0)
    state, reward, done, info = game.make_move(action)
    print(f"Move made: {action}, Reward: {reward}, Done: {done}")
    
    game.render()
    print("✓ SOS Game test passed!\n")

def test_connect4_game():
    print("Testing Connect4 Game...")
    game = Connect4Game()
    
    # Test basic moves
    state = game.reset()
    print("Initial state created")
    
    valid_actions = game.get_valid_actions()
    print(f"Valid columns: {valid_actions}")
    
    # Make a move
    action = 3  # Drop in column 3
    state, reward, done, info = game.make_move(action)
    print(f"Move made: column {action}, Reward: {reward}, Done: {done}")
    
    game.render()
    print("✓ Connect4 Game test passed!\n")

if __name__ == "__main__":
    print("="*50)
    print("GAME IMPLEMENTATIONS TEST")
    print("="*50 + "\n")
    
    test_sos_game()
    test_connect4_game()
    
    print("="*50)
    print("✓ ALL TESTS PASSED!")
    print("="*50)
