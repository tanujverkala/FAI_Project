import React, { useState } from 'react';
import SOSGame from './games/SOSGame';
import Connect4Game from './games/Connect4Game';

const agents = ['Q-Learning', 'SARSA', 'Monte Carlo', 'DQN'];

function GamePlay() {
  const [selectedGame, setSelectedGame] = useState('SOS');
  const [selectedAgent, setSelectedAgent] = useState('Q-Learning');

  return (
    <div>
      <div className="game-selector">
        <h2 style={{ textAlign: 'center', marginBottom: '20px', color: '#333' }}>
          Select Game
        </h2>
        <div className="game-buttons">
          <button
            className={`game-button ${selectedGame === 'SOS' ? 'active' : ''}`}
            onClick={() => setSelectedGame('SOS')}
          >
            SOS Game
          </button>
          <button
            className={`game-button ${selectedGame === 'Connect4' ? 'active' : ''}`}
            onClick={() => setSelectedGame('Connect4')}
          >
            Connect 4
          </button>
        </div>
      </div>

      <div className="agent-selector">
        <label>Select AI Agent:</label>
        <select
          value={selectedAgent}
          onChange={(e) => setSelectedAgent(e.target.value)}
        >
          {agents.map((agent) => (
            <option key={agent} value={agent}>
              {agent}
            </option>
          ))}
        </select>
      </div>

      <div style={{ 
        textAlign: 'center', 
        padding: '12px', 
        background: '#e7f3ff', 
        borderRadius: '8px',
        marginBottom: '20px',
        border: '1px solid #b3d9ff'
      }}>
        <p style={{ margin: 0, color: '#0066cc', fontSize: '0.95rem' }}>
          ℹ️ <strong>Note:</strong> These AI agents are already pre-trained and play at expert level. 
          Visit the "Training Statistics" tab to see how they learned or to train them yourself!
        </p>
      </div>

      {selectedGame === 'SOS' ? (
        <SOSGame agent={selectedAgent} />
      ) : (
        <Connect4Game agent={selectedAgent} />
      )}
    </div>
  );
}

export default GamePlay;
