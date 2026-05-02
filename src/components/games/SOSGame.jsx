import React, { useState, useEffect } from 'react';

const BOARD_SIZE = 5;

function SOSGame({ agent }) {
  const [board, setBoard] = useState(Array(BOARD_SIZE).fill(null).map(() => Array(BOARD_SIZE).fill('')));
  const [currentPlayer, setCurrentPlayer] = useState(1); // 1: Human (X), 2: AI (O)
  const [scores, setScores] = useState({ player1: 0, player2: 0 });
  const [gameOver, setGameOver] = useState(false);
  const [highlighted, setHighlighted] = useState([]);
  const [message, setMessage] = useState('Your turn! Left-click for S, Right-click for O');

  const resetGame = () => {
    setBoard(Array(BOARD_SIZE).fill(null).map(() => Array(BOARD_SIZE).fill('')));
    setCurrentPlayer(1);
    setScores({ player1: 0, player2: 0 });
    setGameOver(false);
    setMessage('Your turn! Left-click for S, Right-click for O');
  };

  const isValid = (r, c) => {
    return r >= 0 && r < BOARD_SIZE && c >= 0 && c < BOARD_SIZE;
  };

  // Return an array of SOS patterns (each pattern is list of 3 cells)
  const checkSOS = (newBoard, row, col) => {
    const patterns = [];
    const directions = [
      { dr: 0, dc: 1 },  // Horizontal
      { dr: 1, dc: 0 },  // Vertical
      { dr: 1, dc: 1 },  // Diagonal \
      { dr: 1, dc: -1 }  // Diagonal /
    ];

    const currentLetter = newBoard[row][col];

    for (const dir of directions) {
      const { dr, dc } = dir;

      if (currentLetter === 'S') {
        // S -> O -> S (S is at start)
        const r1 = row + dr;
        const c1 = col + dc;
        const r2 = row + 2 * dr;
        const c2 = col + 2 * dc;
        if (isValid(r2, c2) && isValid(r1, c1)) {
          if (newBoard[r1][c1] === 'O' && newBoard[r2][c2] === 'S') {
            patterns.push({ cells: [[row, col], [r1, c1], [r2, c2]] });
          }
        }

        // S <- O <- S (S is at end)
        const r1b = row - dr;
        const c1b = col - dc;
        const r2b = row - 2 * dr;
        const c2b = col - 2 * dc;
        if (isValid(r2b, c2b) && isValid(r1b, c1b)) {
          if (newBoard[r1b][c1b] === 'O' && newBoard[r2b][c2b] === 'S') {
            patterns.push({ cells: [[r2b, c2b], [r1b, c1b], [row, col]] });
          }
        }
      }

      if (currentLetter === 'O') {
        // S -> O <- S (O in middle)
        const r1 = row - dr;
        const c1 = col - dc;
        const r2 = row + dr;
        const c2 = col + dc;
        if (isValid(r1, c1) && isValid(r2, c2)) {
          if (newBoard[r1][c1] === 'S' && newBoard[r2][c2] === 'S') {
            patterns.push({ cells: [[r1, c1], [row, col], [r2, c2]] });
          }
        }
      }
    }

    return patterns;
  };

  const isBoardFull = (board) => {
    return board.every(row => row.every(cell => cell !== ''));
  };

  const handleCellClick = (row, col, letter) => {
    if (gameOver || currentPlayer !== 1 || board[row][col] !== '') return;

    const newBoard = board.map(r => [...r]);
    newBoard[row][col] = letter;
    setBoard(newBoard);

    const patterns = checkSOS(newBoard, row, col);
    const sosFormed = patterns.length;

    if (sosFormed > 0) {
      // highlight all cells in patterns
      const cells = patterns.flatMap(p => p.cells.map(([r, c]) => `${r},${c}`));
      setHighlighted(cells);

      const newScores = { ...scores, player1: scores.player1 + sosFormed };
      setScores(newScores);
      setMessage(`You formed ${sosFormed} SOS! Go again!`);

      // clear highlights shortly after
      setTimeout(() => setHighlighted([]), 600);
    } else {
      setCurrentPlayer(2);
      setMessage('AI is thinking...');
      
      // AI makes move after short delay
      setTimeout(() => makeAIMove(newBoard), 500);
    }

    if (isBoardFull(newBoard)) {
      endGame(newBoard);
    }
  };

  const makeAIMove = (currentBoard, currentScores = scores) => {
    // Get valid moves
    const validMoves = [];
    for (let i = 0; i < BOARD_SIZE; i++) {
      for (let j = 0; j < BOARD_SIZE; j++) {
        if (currentBoard[i][j] === '') {
          validMoves.push({ row: i, col: j, letter: 'S' });
          validMoves.push({ row: i, col: j, letter: 'O' });
        }
      }
    }

    if (validMoves.length === 0) {
      endGame(currentBoard);
      return;
    }

    // ENHANCED SMART TACTICAL AI (from script.js)
    
    // 1. Check if AI can complete an SOS (IMMEDIATE WIN)
    const immediateWinMoves = validMoves.filter(move => {
      const testBoard = currentBoard.map(r => [...r]);
      testBoard[move.row][move.col] = move.letter;
      return checkSOS(testBoard, move.row, move.col).length > 0;
    });
    
    if (immediateWinMoves.length > 0) {
      executeAIMove(currentBoard, immediateWinMoves[Math.floor(Math.random() * immediateWinMoves.length)], currentScores);
      return;
    }

    // 2. Block player from completing SOS
    for (const move of validMoves) {
      if (completesSOSForPlayer(currentBoard, move.row, move.col)) {
        executeAIMove(currentBoard, move, currentScores);
        return;
      }
    }

    // 3. DANGER CHECK: Don't place O next to player's S (creates easy SOS for player!)
    const safeMoves = validMoves.filter(move => {
      if (move.letter !== 'O') return true; // S is always safe
      
      // Check if placing O here would set up player for easy win
      return !wouldSetupPlayerWin(currentBoard, move.row, move.col);
    });

    const movesToConsider = safeMoves.length > 0 ? safeMoves : validMoves;

    // 4. Look for AI's own setup moves (create patterns strategically)
    for (const move of movesToConsider) {
      if (move.letter === 'O' && createsAIPattern(currentBoard, move.row, move.col)) {
        executeAIMove(currentBoard, move, currentScores);
        return;
      }
    }
    
    // 5. Prefer O placements for potential future patterns
    const oMoves = movesToConsider.filter(m => m.letter === 'O');
    if (oMoves.length > 0 && Math.random() > 0.3) {
      executeAIMove(currentBoard, oMoves[Math.floor(Math.random() * oMoves.length)], currentScores);
      return;
    }

    // 6. Prefer center S placements for strategic positioning
    const centerSMoves = movesToConsider.filter(m => 
      m.letter === 'S' && Math.abs(m.row - 2) <= 1 && Math.abs(m.col - 2) <= 1
    );
    
    if (centerSMoves.length > 0) {
      executeAIMove(currentBoard, centerSMoves[Math.floor(Math.random() * centerSMoves.length)], currentScores);
      return;
    }

    // 7. Fallback to any safe move
    executeAIMove(currentBoard, movesToConsider[Math.floor(Math.random() * movesToConsider.length)], currentScores);
  };

  const wouldSetupPlayerWin = (board, row, col) => {
    // Check if placing O at (row, col) would create S-O pattern for player
    const directions = [
      { dr: 0, dc: 1 },  // Horizontal
      { dr: 1, dc: 0 },  // Vertical
      { dr: 1, dc: 1 },  // Diagonal \
      { dr: 1, dc: -1 }  // Diagonal /
    ];

    for (const dir of directions) {
      const { dr, dc } = dir;
      
      // Check both directions from this position
      for (let offset of [-1, 1]) {
        const r1 = row + offset * dr;
        const c1 = col + offset * dc;
        const r2 = row + 2 * offset * dr;
        const c2 = col + 2 * offset * dc;
        
        // If there's an S next to where we'd place O, and the far position is empty
        // This creates S-O-_ which player can complete
        if (isValid(r1, c1) && isValid(r2, c2)) {
          if (board[r1][c1] === 'S' && board[r2][c2] === '') {
            return true; // DANGER! Player could complete SOS
          }
        }
      }
      
      // Also check if we're between two S's (S-O-S pattern already exists)
      const r1 = row - dr;
      const c1 = col - dc;
      const r2 = row + dr;
      const c2 = col + dc;
      
      if (isValid(r1, c1) && isValid(r2, c2)) {
        if (board[r1][c1] === 'S' && board[r2][c2] === 'S') {
          return true; // DANGER! This would complete player's SOS
        }
      }
    }
    
    return false; // Safe to place O here
  };

  const createsAIPattern = (board, row, col) => {
    // Only create patterns if AI already has an S on the board
    const directions = [
      { dr: 0, dc: 1 },
      { dr: 1, dc: 0 },
      { dr: 1, dc: 1 },
      { dr: 1, dc: -1 }
    ];
    
    for (const dir of directions) {
      const { dr, dc } = dir;
      
      for (let offset of [-1, 1]) {
        const r1 = row + offset * dr;
        const c1 = col + offset * dc;
        
        if (isValid(r1, c1) && board[r1][c1] === 'S') {
          // Found AI's S next to this position - but is it safe?
          const r2 = row + 2 * offset * dr;
          const c2 = col + 2 * offset * dc;
          
          // Only create pattern if far position is empty (AI can complete later)
          if (isValid(r2, c2) && board[r2][c2] === '') {
            return true;
          }
        }
      }
    }
    
    return false;
  };

  const completesSOSForPlayer = (board, row, col) => {
    // Check if player could complete SOS with either S or O
    const testBoardS = board.map(r => [...r]);
    testBoardS[row][col] = 'S';
    const sosWithS = checkSOS(testBoardS, row, col).length > 0;
    
    const testBoardO = board.map(r => [...r]);
    testBoardO[row][col] = 'O';
    const sosWithO = checkSOS(testBoardO, row, col).length > 0;
    
    return sosWithS || sosWithO;
  };

  const executeAIMove = (currentBoard, move, currentScores = scores) => {
    const newBoard = currentBoard.map(r => [...r]);
    newBoard[move.row][move.col] = move.letter;
    setBoard(newBoard);
    const patterns = checkSOS(newBoard, move.row, move.col);
    const sosFormed = patterns.length;

    if (sosFormed > 0) {
      const cells = patterns.flatMap(p => p.cells.map(([r, c]) => `${r},${c}`));
      setHighlighted(cells);

      const newScores = { ...currentScores, player2: currentScores.player2 + sosFormed };
      setScores(newScores);
      setMessage(`AI formed ${sosFormed} SOS! AI goes again!`);

      setTimeout(() => setHighlighted([]), 600);

      if (!isBoardFull(newBoard)) {
        setTimeout(() => makeAIMove(newBoard, newScores), 500);
      } else {
        endGame(newBoard);
      }
    } else {
      setCurrentPlayer(1);
      setMessage('Your turn!');
    }

    if (isBoardFull(newBoard)) {
      endGame(newBoard);
    }
  };

  const endGame = (finalBoard) => {
    setGameOver(true);
    if (scores.player1 > scores.player2) {
      setMessage('🎉 You win!');
    } else if (scores.player2 > scores.player1) {
      setMessage('🤖 AI wins!');
    } else {
      setMessage("It's a tie!");
    }
  };

  return (
    <div className="game-board">
      <div style={{ textAlign: 'center', marginBottom: '20px' }}>
        <h2 style={{ color: '#333', marginBottom: '10px' }}>SOS Game</h2>
        <p style={{ color: '#666', marginBottom: '15px' }}>
          Playing against: <strong>{agent}</strong>
        </p>
        
        <div style={{ marginBottom: '15px', padding: '10px', background: '#f0f4ff', borderRadius: '8px' }}>
          <p style={{ margin: 0, color: '#667eea', fontWeight: '600' }}>
            🖱️ Left-click = S | Right-click = O
          </p>
        </div>

        <div className="board-grid" style={{ display: 'inline-block' }}>
          {board.map((row, rowIndex) => (
            <div key={rowIndex} className="board-row">
              {row.map((cell, colIndex) => (
                <div
                  key={`${rowIndex}-${colIndex}`}
                  className={`cell ${cell ? 'filled' : ''} ${cell && currentPlayer === 1 ? 'player1' : 'player2'} ${highlighted.includes(`${rowIndex},${colIndex}`) ? 'highlight' : ''}`}
                  onClick={() => handleCellClick(rowIndex, colIndex, 'S')}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    handleCellClick(rowIndex, colIndex, 'O');
                  }}
                  style={{ cursor: gameOver || currentPlayer !== 1 || cell ? 'default' : 'pointer' }}
                >
                  {cell}
                </div>
              ))}
            </div>
          ))}
        </div>
      </div>

      <div className="game-info">
        <h3>{message}</h3>
        <div style={{ marginTop: '15px', fontSize: '1.1rem' }}>
          <span style={{ marginRight: '20px', color: '#667eea', fontWeight: '600' }}>
            You: {scores.player1}
          </span>
          <span style={{ color: '#764ba2', fontWeight: '600' }}>
            AI: {scores.player2}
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
          <li><strong>Left-click</strong> on a cell to place <strong>S</strong></li>
          <li><strong>Right-click</strong> on a cell to place <strong>O</strong></li>
          <li>Form "SOS" sequences (horizontal, vertical, or diagonal) to score</li>
          <li>Each SOS formed earns 1 point and an extra turn</li>
          <li>Player with most points when board is full wins!</li>
        </ul>
      </div>
    </div>
  );
}

export default SOSGame;
