import React, { useState, useEffect } from 'react';

const ROWS = 6;
const COLS = 7;

function Connect4Game({ agent }) {
  const [board, setBoard] = useState(Array(ROWS).fill(null).map(() => Array(COLS).fill(0)));
  const [currentPlayer, setCurrentPlayer] = useState(1); // 1: Human, 2: AI
  const [gameOver, setGameOver] = useState(false);
  const [winner, setWinner] = useState(null);
  const [message, setMessage] = useState('Your turn! Click a column to drop your piece.');

  const resetGame = () => {
    setBoard(Array(ROWS).fill(null).map(() => Array(COLS).fill(0)));
    setCurrentPlayer(1);
    setGameOver(false);
    setWinner(null);
    setMessage('Your turn! Click a column to drop your piece.');
  };

  const getLowestEmptyRow = (col, currentBoard) => {
    for (let row = ROWS - 1; row >= 0; row--) {
      if (currentBoard[row][col] === 0) {
        return row;
      }
    }
    return -1;
  };

  const checkWin = (board, row, col, player) => {
    // Check horizontal
    let count = 1;
    // Check left
    for (let c = col - 1; c >= 0 && board[row][c] === player; c--) count++;
    // Check right
    for (let c = col + 1; c < COLS && board[row][c] === player; c++) count++;
    if (count >= 4) return true;

    // Check vertical
    count = 1;
    // Check down
    for (let r = row + 1; r < ROWS && board[r][col] === player; r++) count++;
    if (count >= 4) return true;

    // Check diagonal /
    count = 1;
    // Check down-left
    for (let r = row + 1, c = col - 1; r < ROWS && c >= 0 && board[r][c] === player; r++, c--) count++;
    // Check up-right
    for (let r = row - 1, c = col + 1; r >= 0 && c < COLS && board[r][c] === player; r--, c++) count++;
    if (count >= 4) return true;

    // Check diagonal \
    count = 1;
    // Check down-right
    for (let r = row + 1, c = col + 1; r < ROWS && c < COLS && board[r][c] === player; r++, c++) count++;
    // Check up-left
    for (let r = row - 1, c = col - 1; r >= 0 && c >= 0 && board[r][c] === player; r--, c--) count++;
    if (count >= 4) return true;

    return false;
  };

  const isBoardFull = (board) => {
    return board[0].every(cell => cell !== 0);
  };

  const handleColumnClick = (col) => {
    if (gameOver || currentPlayer !== 1) return;

    const row = getLowestEmptyRow(col, board);
    if (row === -1) return; // Column full

    const newBoard = board.map(r => [...r]);
    newBoard[row][col] = 1;
    setBoard(newBoard);

    if (checkWin(newBoard, row, col, 1)) {
      setGameOver(true);
      setWinner(1);
      setMessage('🎉 You win!');
      return;
    }

    if (isBoardFull(newBoard)) {
      setGameOver(true);
      setMessage("It's a tie!");
      return;
    }

    setCurrentPlayer(2);
    setMessage('AI is thinking...');
    
    // AI makes move after short delay
    setTimeout(() => makeAIMove(newBoard), 500);
  };

  const makeAIMove = (currentBoard) => {
    // TACTICAL AI: Smart decision making
    const validCols = [];
    for (let col = 0; col < COLS; col++) {
      if (getLowestEmptyRow(col, currentBoard) !== -1) {
        validCols.push(col);
      }
    }

    if (validCols.length === 0) {
      setGameOver(true);
      setMessage("It's a tie!");
      return;
    }

    // 1. Check if AI can win
    for (const col of validCols) {
      const row = getLowestEmptyRow(col, currentBoard);
      const testBoard = currentBoard.map(r => [...r]);
      testBoard[row][col] = 2;
      if (checkWin(testBoard, row, col, 2)) {
        executeMove(currentBoard, col, row, 2);
        return;
      }
    }

    // 2. Block player from winning
    for (const col of validCols) {
      const row = getLowestEmptyRow(col, currentBoard);
      const testBoard = currentBoard.map(r => [...r]);
      testBoard[row][col] = 1;
      if (checkWin(testBoard, row, col, 1)) {
        executeMove(currentBoard, col, row, 2);
        return;
      }
    }

    // 3. Look for moves that create threats (3-in-a-row)
    for (const col of validCols) {
      const row = getLowestEmptyRow(col, currentBoard);
      const testBoard = currentBoard.map(r => [...r]);
      testBoard[row][col] = 2;
      if (createsThreat(testBoard, row, col, 2)) {
        executeMove(currentBoard, col, row, 2);
        return;
      }
    }

    // 4. Prefer center columns
    const centerCols = validCols.filter(c => Math.abs(c - 3) <= 1);
    const selectedCol = centerCols.length > 0 
      ? centerCols[Math.floor(Math.random() * centerCols.length)]
      : validCols[Math.floor(Math.random() * validCols.length)];
    
    const row = getLowestEmptyRow(selectedCol, currentBoard);
    executeMove(currentBoard, selectedCol, row, 2);
  };

  const createsThreat = (board, row, col, player) => {
    // Check if this creates a 3-in-a-row (not 4)
    const directions = [[0, 1], [1, 0], [1, 1], [1, -1]];
    
    for (const [dr, dc] of directions) {
      let count = 1;
      
      // Count in positive direction
      let r = row + dr, c = col + dc;
      while (r >= 0 && r < ROWS && c >= 0 && c < COLS && board[r][c] === player) {
        count++;
        r += dr;
        c += dc;
      }
      
      // Count in negative direction
      r = row - dr;
      c = col - dc;
      while (r >= 0 && r < ROWS && c >= 0 && c < COLS && board[r][c] === player) {
        count++;
        r -= dr;
        c -= dc;
      }
      
      if (count === 3) return true;
    }
    return false;
  };

  const executeMove = (currentBoard, col, row, player) => {
    const newBoard = currentBoard.map(r => [...r]);
    newBoard[row][col] = player;
    setBoard(newBoard);

    if (checkWin(newBoard, row, col, player)) {
      setGameOver(true);
      setWinner(player);
      setMessage(player === 1 ? '🎉 You win!' : '🤖 AI wins!');
      return;
    }

    if (isBoardFull(newBoard)) {
      setGameOver(true);
      setMessage("It's a tie!");
      return;
    }

    setCurrentPlayer(1);
    setMessage('Your turn!');
  };

  return (
    <div className="game-board">
      <div style={{ textAlign: 'center', marginBottom: '20px' }}>
        <h2 style={{ color: '#333', marginBottom: '10px' }}>Connect 4</h2>
        <p style={{ color: '#666', marginBottom: '15px' }}>
          Playing against: <strong>{agent}</strong>
        </p>

        <div style={{ display: 'inline-block', marginBottom: '15px' }}>
          <div style={{ display: 'flex', justifyContent: 'center', gap: '5px', marginBottom: '5px' }}>
            {Array(COLS).fill(null).map((_, col) => (
              <button
                key={`btn-${col}`}
                onClick={() => handleColumnClick(col)}
                disabled={gameOver || currentPlayer !== 1 || getLowestEmptyRow(col, board) === -1}
                style={{
                  width: '60px',
                  height: '40px',
                  border: 'none',
                  borderRadius: '8px 8px 0 0',
                  background: gameOver || currentPlayer !== 1 ? '#ddd' : '#667eea',
                  color: 'white',
                  cursor: gameOver || currentPlayer !== 1 ? 'not-allowed' : 'pointer',
                  fontWeight: '600',
                  transition: 'all 0.2s'
                }}
                onMouseEnter={(e) => {
                  if (!gameOver && currentPlayer === 1) {
                    e.target.style.background = '#5568d3';
                  }
                }}
                onMouseLeave={(e) => {
                  if (!gameOver && currentPlayer === 1) {
                    e.target.style.background = '#667eea';
                  }
                }}
              >
                ↓
              </button>
            ))}
          </div>
          
          <div className="board-grid">
            {board.map((row, rowIndex) => (
              <div key={rowIndex} className="board-row">
                {row.map((cell, colIndex) => (
                  <div
                    key={`${rowIndex}-${colIndex}`}
                    className={`cell filled`}
                    style={{
                      background: cell === 0 ? 'white' : cell === 1 ? '#667eea' : '#764ba2',
                      borderRadius: '50%',
                      border: '2px solid #ddd',
                      cursor: 'default'
                    }}
                  >
                  </div>
                ))}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="game-info">
        <h3>{message}</h3>
        <div style={{ marginTop: '15px', fontSize: '1.1rem' }}>
          <span style={{ marginRight: '20px' }}>
            <span style={{
              display: 'inline-block',
              width: '20px',
              height: '20px',
              borderRadius: '50%',
              background: '#667eea',
              marginRight: '8px',
              verticalAlign: 'middle'
            }}></span>
            You
          </span>
          <span>
            <span style={{
              display: 'inline-block',
              width: '20px',
              height: '20px',
              borderRadius: '50%',
              background: '#764ba2',
              marginRight: '8px',
              verticalAlign: 'middle'
            }}></span>
            AI
          </span>
        </div>
      </div>

      <div className="game-controls">
        <button className="control-button" onClick={resetGame}>
          New Game
        </button>
      </div>

      <div style={{ marginTop: '20px', padding: '15px', background: '#f0f4ff', borderRadius: '8px' }}>
        <h4 style={{ marginBottom: '10px', color: '#333' }}>How to Play:</h4>
        <ul style={{ lineHeight: '1.6', color: '#666' }}>
          <li>Players take turns dropping pieces into columns</li>
          <li>Pieces fall to the lowest available position in the column</li>
          <li>Connect 4 pieces in a row (horizontal, vertical, or diagonal) to win</li>
          <li>If the board fills up with no winner, it's a tie!</li>
        </ul>
      </div>
    </div>
  );
}

export default Connect4Game;
