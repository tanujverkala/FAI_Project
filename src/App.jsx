import React, { useState } from 'react';
import GamePlay from './components/GamePlay';
import Statistics from './components/Statistics';
import './index.css';

function App() {
  const [activeTab, setActiveTab] = useState('stats');

  return (
    <div className="app">
      <div className="container">
        <header className="header">
          <h1>🎮 RL Game Agents</h1>
          <p>Reinforcement Learning Agents playing SOS and Connect4</p>
        </header>

        <nav className="nav-tabs">
          <button
            className={`tab-button ${activeTab === 'stats' ? 'active' : ''}`}
            onClick={() => setActiveTab('stats')}
          >
            Training Statistics
          </button>
          <button
            className={`tab-button ${activeTab === 'play' ? 'active' : ''}`}
            onClick={() => setActiveTab('play')}
          >
            Play Against AI
          </button>
        </nav>

        <div className="content-card">
          {activeTab === 'stats' ? <Statistics /> : <GamePlay />}
        </div>
      </div>
    </div>
  );
}

export default App;
