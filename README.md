# RL Game Agents

Reinforcement learning algorithms (Q-Learning, SARSA, Monte Carlo, DQN) applied to SOS and Connect4 games.

## Stack

Backend: Python, NumPy, PyTorch  
Frontend: React, Vite

## Requirements

Node.js 16+, Python 3.8+

## Setup

```
pip install -r requirements.txt
npm install
```

## Structure

```
backend/agents/     - RL algorithms
backend/games/      - Game logic
backend/train.py    - Training script
src/components/     - React UI
```

## Run

```
npm run dev
python backend/train.py
python backend/utils.py
npm run build
```

## Agents

Q-Learning: Off-policy TD learning  
SARSA: On-policy TD learning  
Monte Carlo: Episode-based learning  
DQN: Neural network function approximation

## Games

SOS: 5x5 grid, form SOS sequences  
Connect4: 6x7 board, connect 4 pieces
