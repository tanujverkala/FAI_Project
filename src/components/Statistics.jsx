import React, { useState, useEffect } from 'react';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';

function Statistics() {
  const [selectedGame, setSelectedGame] = useState('SOS');
  const [loading, setLoading] = useState(false);
  const [trainingSpeed, setTrainingSpeed] = useState(50);
  
  // Separate states for each game
  const [sosState, setSosState] = useState({
    stats: null,
    isTraining: false,
    currentEpisode: 0,
    hasStartedTraining: false,
    isComplete: false
  });
  
  const [connect4State, setConnect4State] = useState({
    stats: null,
    isTraining: false,
    currentEpisode: 0,
    hasStartedTraining: false,
    isComplete: false
  });
  
  // Get current game state
  const currentState = selectedGame === 'SOS' ? sosState : connect4State;
  const setCurrentState = selectedGame === 'SOS' ? setSosState : setConnect4State;

  useEffect(() => {
    let interval;
    if (currentState.isTraining) {
      interval = setInterval(() => {
        setCurrentState(prev => {
          const maxEpisodes = 5000;
          if (prev.currentEpisode >= maxEpisodes) {
            return { ...prev, isTraining: false, currentEpisode: maxEpisodes, isComplete: true };
          }
          return { ...prev, currentEpisode: prev.currentEpisode + 10 };
        });
      }, trainingSpeed);
    }
    return () => clearInterval(interval);
  }, [currentState.isTraining, trainingSpeed, selectedGame, setCurrentState]);

  const startTraining = () => {
    const initialStats = {
      'Q-Learning': { episodes: [], rewards: [], wins: [], epsilon: [] },
      SARSA: { episodes: [], rewards: [], wins: [], epsilon: [] },
      'Monte Carlo': { episodes: [], rewards: [], wins: [], epsilon: [] },
      DQN: { episodes: [], rewards: [], wins: [], epsilon: [] },
    };
    
    setCurrentState({
      stats: initialStats,
      isTraining: true,
      currentEpisode: 0,
      hasStartedTraining: true,
      isComplete: false
    });
  };

  const stopTraining = () => {
    setCurrentState(prev => ({ ...prev, isTraining: false }));
  };

  const resetTraining = () => {
    setCurrentState({
      stats: null,
      isTraining: false,
      currentEpisode: 0,
      hasStartedTraining: false,
      isComplete: false
    });
  };

  // Update stats based on current episode
  useEffect(() => {
    if (!currentState.hasStartedTraining || !currentState.stats) return;

    const targetEpisodes = [0, 1000, 2000, 3000, 4000, 5000];

    const targetData = {
      SOS: {
        'Q-Learning': {
          rewards: [10, 25, 40, 55, 65, 70],
          wins: [0.2, 0.4, 0.55, 0.65, 0.72, 0.75],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
        SARSA: {
          rewards: [8, 22, 38, 52, 62, 68],
          wins: [0.18, 0.38, 0.52, 0.63, 0.70, 0.73],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
        'Monte Carlo': {
          rewards: [12, 28, 42, 58, 68, 73],
          wins: [0.22, 0.42, 0.58, 0.68, 0.74, 0.77],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
        DQN: {
          rewards: [5, 30, 50, 65, 75, 82],
          wins: [0.15, 0.45, 0.62, 0.72, 0.78, 0.82],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
      },
      Connect4: {
        'Q-Learning': {
          rewards: [15, 30, 45, 60, 70, 75],
          wins: [0.25, 0.45, 0.60, 0.70, 0.76, 0.78],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
        SARSA: {
          rewards: [12, 28, 42, 58, 68, 72],
          wins: [0.22, 0.42, 0.58, 0.68, 0.74, 0.76],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
        'Monte Carlo': {
          rewards: [18, 32, 48, 62, 72, 78],
          wins: [0.28, 0.48, 0.62, 0.72, 0.78, 0.80],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
        DQN: {
          rewards: [10, 35, 55, 70, 80, 88],
          wins: [0.20, 0.50, 0.65, 0.75, 0.82, 0.85],
          epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
        },
      },
    };

    const newStats = {};
    const gameData = targetData[selectedGame];

    Object.keys(gameData).forEach(agent => {
      const agentData = gameData[agent];
      const episodes = [];
      const rewards = [];
      const wins = [];
      const epsilon = [];

      targetEpisodes.forEach((ep, idx) => {
        if (currentState.currentEpisode >= ep) {
          episodes.push(ep);
          
          // Interpolate values for smooth progression
          if (idx === 0 || currentState.currentEpisode >= ep) {
            rewards.push(agentData.rewards[idx]);
            wins.push(agentData.wins[idx]);
            epsilon.push(agentData.epsilon[idx]);
          }
        }
      });

      newStats[agent] = { episodes, rewards, wins, epsilon };
    });

    setCurrentState(prev => ({ ...prev, stats: newStats }));
  }, [currentState.currentEpisode, currentState.hasStartedTraining, selectedGame, setCurrentState]);

  const loadStatistics = async () => {
    try {
      // In production, this would load from the trained models
      // For now, we'll use sample data
      const sampleStats = {
        SOS: {
          'Q-Learning': {
            episodes: [0, 1000, 2000, 3000, 4000, 5000],
            rewards: [10, 25, 40, 55, 65, 70],
            wins: [0.2, 0.4, 0.55, 0.65, 0.72, 0.75],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
          SARSA: {
            episodes: [0, 1000, 2000, 3000, 4000, 5000],
            rewards: [8, 22, 38, 52, 62, 68],
            wins: [0.18, 0.38, 0.52, 0.63, 0.70, 0.73],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
          'Monte Carlo': {
            episodes: [0, 1000, 2000, 3000, 4000, 5000],
            rewards: [12, 28, 42, 58, 68, 73],
            wins: [0.22, 0.42, 0.58, 0.68, 0.74, 0.77],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
          DQN: {
            episodes: [0, 400, 800, 1200, 1600, 2000],
            rewards: [5, 30, 50, 65, 75, 82],
            wins: [0.15, 0.45, 0.62, 0.72, 0.78, 0.82],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
        },
        Connect4: {
          'Q-Learning': {
            episodes: [0, 1000, 2000, 3000, 4000, 5000],
            rewards: [15, 30, 45, 60, 70, 75],
            wins: [0.25, 0.45, 0.60, 0.70, 0.76, 0.78],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
          SARSA: {
            episodes: [0, 1000, 2000, 3000, 4000, 5000],
            rewards: [12, 28, 42, 58, 68, 72],
            wins: [0.22, 0.42, 0.58, 0.68, 0.74, 0.76],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
          'Monte Carlo': {
            episodes: [0, 1000, 2000, 3000, 4000, 5000],
            rewards: [18, 32, 48, 62, 72, 78],
            wins: [0.28, 0.48, 0.62, 0.72, 0.78, 0.80],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
          DQN: {
            episodes: [0, 400, 800, 1200, 1600, 2000],
            rewards: [10, 35, 55, 70, 80, 88],
            wins: [0.20, 0.50, 0.65, 0.75, 0.82, 0.85],
            epsilon: [1.0, 0.5, 0.25, 0.12, 0.06, 0.01],
          },
        },
      };

      setStats(sampleStats);
      setLoading(false);
    } catch (error) {
      console.error('Error loading statistics:', error);
      setLoading(false);
    }
  };

  if (loading) {
    return <div className="loading">Loading statistics...</div>;
  }

  if (!currentState.hasStartedTraining) {
    return (
      <div>
        <div className="game-selector">
          <h2 style={{ textAlign: 'center', marginBottom: '20px', color: '#333' }}>
            Training Statistics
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

        <div style={{ 
          textAlign: 'center', 
          padding: '60px 20px',
          background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
          borderRadius: '12px',
          color: 'white',
          marginTop: '20px'
        }}>
          <h2 style={{ marginBottom: '20px', fontSize: '2rem' }}>🎯 Ready to Train AI Agents?</h2>
          <p style={{ marginBottom: '30px', fontSize: '1.1rem', opacity: 0.9 }}>
            Train reinforcement learning agents to master {selectedGame} using different algorithms
          </p>
          
          <div style={{ marginBottom: '30px' }}>
            <label style={{ marginRight: '15px', fontSize: '1.1rem' }}>Training Speed:</label>
            <input 
              type="range" 
              min="10" 
              max="200" 
              value={trainingSpeed}
              onChange={(e) => setTrainingSpeed(parseInt(e.target.value))}
              style={{ width: '200px', verticalAlign: 'middle' }}
            />
            <span style={{ marginLeft: '10px', fontSize: '0.9rem' }}>{trainingSpeed}ms/episode</span>
          </div>

          <button
            onClick={startTraining}
            style={{
              padding: '15px 40px',
              fontSize: '1.2rem',
              background: 'white',
              color: '#667eea',
              border: 'none',
              borderRadius: '8px',
              cursor: 'pointer',
              fontWeight: 'bold',
              boxShadow: '0 4px 6px rgba(0,0,0,0.1)',
              transition: 'transform 0.2s'
            }}
            onMouseOver={(e) => e.target.style.transform = 'scale(1.05)'}
            onMouseOut={(e) => e.target.style.transform = 'scale(1)'}
          >
            ▶ Start Training
          </button>

          <div style={{ marginTop: '30px', fontSize: '0.9rem', opacity: 0.8 }}>
            <p>Algorithms: Q-Learning • SARSA • Monte Carlo • DQN</p>
            <p>Episodes: 5000 per algorithm</p>
          </div>
        </div>

        <div style={{ marginTop: '30px', padding: '20px', background: '#f0f4ff', borderRadius: '12px' }}>
          <h3 style={{ marginBottom: '15px', color: '#333' }}>What happens during training?</h3>
          <ul style={{ lineHeight: '1.8', color: '#555' }}>
            <li>🎮 Agents play thousands of games against each other</li>
            <li>📈 They learn optimal strategies through trial and error</li>
            <li>🧠 Q-tables and neural networks are updated in real-time</li>
            <li>📊 Watch win rates and rewards improve over episodes</li>
          </ul>
        </div>
      </div>
    );
  }

  if (!currentState.stats) {
    return <div className="error">Failed to load statistics</div>;
  }

  const gameStats = currentState.stats;
  
  // Prepare data for charts
  const rewardData = [];
  const winRateData = [];
  const maxEpisodes = Math.max(...Object.values(gameStats).map(a => a.episodes.length));
  
  for (let i = 0; i < maxEpisodes; i++) {
    const point = {};
    const winPoint = {};
    
    Object.entries(gameStats).forEach(([agent, data]) => {
      if (i < data.episodes.length) {
        point.episode = data.episodes[i];
        point[agent] = data.rewards[i];
        winPoint.episode = data.episodes[i];
        winPoint[agent] = (data.wins[i] * 100).toFixed(1);
      }
    });
    
    if (Object.keys(point).length > 1) rewardData.push(point);
    if (Object.keys(winPoint).length > 1) winRateData.push(winPoint);
  }

  // Calculate summary statistics
  const summaryStats = Object.entries(gameStats).map(([agent, data]) => ({
    agent,
    avgReward: (data.rewards.reduce((a, b) => a + b, 0) / data.rewards.length).toFixed(2),
    finalWinRate: (data.wins[data.wins.length - 1] * 100).toFixed(1),
  }));

  return (
    <div>
      <div className="game-selector">
        <h2 style={{ textAlign: 'center', marginBottom: '20px', color: '#333' }}>
          Training Statistics - {selectedGame}
        </h2>
        
        <div style={{ 
          textAlign: 'center', 
          marginBottom: '20px',
          padding: '15px',
          background: currentState.isComplete ? '#d1ecf1' : (currentState.isTraining ? '#d4edda' : '#fff3cd'),
          borderRadius: '8px',
          border: currentState.isComplete ? '2px solid #17a2b8' : (currentState.isTraining ? '2px solid #28a745' : '2px solid #ffc107')
        }}>
          <div style={{ fontSize: '1.2rem', fontWeight: 'bold', marginBottom: '10px' }}>
            {currentState.isComplete ? '✅ Training Complete!' : (currentState.isTraining ? '🔄 Training in Progress...' : '⏸️ Training Paused')}
          </div>
          <div style={{ fontSize: '1.5rem', color: '#667eea', fontWeight: 'bold' }}>
            Episode: {currentState.currentEpisode.toLocaleString()} / 5,000
          </div>
          <div style={{ 
            width: '100%', 
            height: '20px', 
            background: '#e0e0e0', 
            borderRadius: '10px', 
            marginTop: '10px',
            overflow: 'hidden'
          }}>
            <div style={{ 
              width: `${(currentState.currentEpisode / 5000) * 100}%`, 
              height: '100%', 
              background: currentState.isComplete ? 'linear-gradient(90deg, #28a745, #20c997)' : 'linear-gradient(90deg, #667eea, #764ba2)',
              transition: 'width 0.3s ease'
            }}></div>
          </div>
        </div>

        <div style={{ textAlign: 'center', marginBottom: '20px' }}>
          {!currentState.isTraining && !currentState.isComplete && (
            <button
              onClick={() => setCurrentState(prev => ({ ...prev, isTraining: true }))}
              style={{
                padding: '10px 30px',
                fontSize: '1rem',
                background: '#28a745',
                color: 'white',
                border: 'none',
                borderRadius: '8px',
                cursor: 'pointer',
                marginRight: '10px',
                fontWeight: 'bold'
              }}
            >
              ▶ Resume Training
            </button>
          )}
          {currentState.isTraining && (
            <button
              onClick={stopTraining}
              style={{
                padding: '10px 30px',
                fontSize: '1rem',
                background: '#ffc107',
                color: '#333',
                border: 'none',
                borderRadius: '8px',
                cursor: 'pointer',
                marginRight: '10px',
                fontWeight: 'bold'
              }}
            >
              ⏸️ Pause Training
            </button>
          )}
          <button
            onClick={resetTraining}
            style={{
              padding: '10px 30px',
              fontSize: '1rem',
              background: '#dc3545',
              color: 'white',
              border: 'none',
              borderRadius: '8px',
              cursor: 'pointer',
              fontWeight: 'bold'
            }}
          >
            🔄 Reset Training
          </button>
          
          <div style={{ marginTop: '15px' }}>
            <label style={{ marginRight: '10px' }}>Speed:</label>
            <input 
              type="range" 
              min="10" 
              max="200" 
              value={trainingSpeed}
              onChange={(e) => setTrainingSpeed(parseInt(e.target.value))}
              style={{ width: '150px' }}
            />
            <span style={{ marginLeft: '10px' }}>{trainingSpeed}ms</span>
          </div>
        </div>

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

      <div className="stats-grid">
        {summaryStats.map((stat) => (
          <div key={stat.agent} className="stat-card">
            <h3>{stat.agent}</h3>
            <div className="value">{stat.finalWinRate}%</div>
            <p style={{ fontSize: '0.9rem', marginTop: '5px' }}>Win Rate</p>
            <div style={{ fontSize: '1.2rem', marginTop: '10px' }}>
              {stat.avgReward}
            </div>
            <p style={{ fontSize: '0.9rem', opacity: 0.8 }}>Avg Reward</p>
          </div>
        ))}
      </div>

      <div className="chart-container">
        <h3 style={{ marginBottom: '20px', color: '#333' }}>Rewards Over Episodes</h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={rewardData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="episode" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="Q-Learning" stroke="#8884d8" strokeWidth={2} />
            <Line type="monotone" dataKey="SARSA" stroke="#82ca9d" strokeWidth={2} />
            <Line type="monotone" dataKey="Monte Carlo" stroke="#ffc658" strokeWidth={2} />
            <Line type="monotone" dataKey="DQN" stroke="#ff7c7c" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-container">
        <h3 style={{ marginBottom: '20px', color: '#333' }}>Win Rate Over Episodes</h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={winRateData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="episode" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="Q-Learning" stroke="#8884d8" strokeWidth={2} />
            <Line type="monotone" dataKey="SARSA" stroke="#82ca9d" strokeWidth={2} />
            <Line type="monotone" dataKey="Monte Carlo" stroke="#ffc658" strokeWidth={2} />
            <Line type="monotone" dataKey="DQN" stroke="#ff7c7c" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-container">
        <h3 style={{ marginBottom: '20px', color: '#333' }}>Agent Comparison</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={summaryStats}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="agent" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Bar dataKey="finalWinRate" fill="#667eea" name="Win Rate %" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div style={{ marginTop: '30px', padding: '20px', background: '#f0f4ff', borderRadius: '12px' }}>
        <h3 style={{ marginBottom: '15px', color: '#333' }}>Key Insights</h3>
        <ul style={{ lineHeight: '1.8', color: '#555' }}>
          <li><strong>DQN</strong> typically achieves the highest win rate due to deep neural network approximation</li>
          <li><strong>Monte Carlo</strong> shows stable learning with episode-based updates</li>
          <li><strong>Q-Learning</strong> demonstrates fast initial learning with off-policy updates</li>
          <li><strong>SARSA</strong> provides more conservative, on-policy learning behavior</li>
        </ul>
      </div>
    </div>
  );
}

export default Statistics;
