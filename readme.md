# RL Coin Collector – Reinforcement Learning Agent in a Grid World

A simple grid-based game where an agent learns to collect 10 coins as efficiently as possible while avoiding walls — implemented using **tabular Q-learning**.

The agent is trained offline (non-graphical environment), the learned Q-table is saved, and then visualized in a Pygame window where you can watch the trained policy in action.

## Demo / Result

**Training progress** (last 100 episodes average):

- Coins collected: ~10.0 / 10  
- Moves per episode: ~85–95  
- Cumulative reward: ~141–142

**Trained agent performance** (after ~8000 episodes):

- Usually solves the task in **80–110 moves** (depending on random coin spawns)

### Testing Video Placeholder

<video controls src="Screen Recording 2026-02-06 at 16.02.54.mov" title="Title"></video>
Test video you can see downloading "test_video.mov"

## Project Structure

```
rl-coin-collector/
├── env.py              # Game environment (shared between train & test)
├── train.py            # Trains Q-learning agent + saves model + creates plots
├── test.py             # Loads saved Q-table and visualizes agent playing in Pygame
├── q_table.pkl         # Saved Q-table (after training)
├── training_stats.npz  # Numpy arrays with rewards, lengths, coins history
├── training_curves.png # Learning curves (rewards, moves, coins collected)
└── README.md
```

## Features

- Tabular Q-learning (no neural networks)
- Fixed maze with walls
- Random coin respawn after collection
- Goal: collect 10 coins
- Reward shaping: small move penalty, big coin bonus, extra win bonus
- Training visualization via matplotlib plots
- Pygame visualization of the trained policy
- Model persistence (save/load Q-table)

## Requirements

- Python 3.8+
- Dependencies:
  ```text
  numpy
  matplotlib
  pygame
  ```

## Installation

```bash
# Recommended: use conda / miniforge
conda create -n rl-game python=3.10
conda activate rl-game

# or with pip + virtualenv
# python -m venv venv
# source venv/bin/activate    # or venv\Scripts\activate on Windows

pip install numpy matplotlib pygame
```

## Usage

### 1. Train the agent

```bash
python train.py
```

- Trains for 8000 episodes (≈ 2–6 minutes depending on hardware)
- Saves `q_table.pkl`
- Saves training statistics (`training_stats.npz`)
- Creates learning curves plot → `training_curves.png`

### 2. Watch the trained agent play

```bash
python test.py
```

- Loads `q_table.pkl`
- Runs 5 episodes by default (you can change `episodes=` in the file)
- Shows Pygame window with agent movement
- Prints results to terminal

## Hyperparameters (in `train.py`)

You can tune these values:

```python
episodes       = 8000
alpha          = 0.12     # learning rate
gamma          = 0.995    # discount factor
epsilon_start  = 1.0
epsilon_min    = 0.02
epsilon_decay  = 0.9992   # quite slow decay → good exploration
```
