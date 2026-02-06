# env.py
import random
import numpy as np

class CoinCollectorEnv:
    def __init__(self, seed=None):
        self.GRID_WIDTH = 15
        self.GRID_HEIGHT = 10
        
        self.LEVEL_MAP = [
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
            [1,0,0,0,0,0,1,0,0,0,0,0,0,0,1],
            [1,0,1,1,0,0,1,0,1,1,1,0,1,0,1],
            [1,0,0,0,0,0,0,0,0,0,1,0,1,0,1],
            [1,1,0,1,1,1,0,1,1,0,1,0,0,0,1],
            [1,0,0,0,0,0,0,0,1,0,0,0,1,0,1],
            [1,0,1,1,1,0,1,0,1,1,1,0,1,0,1],
            [1,0,0,0,1,0,0,0,0,0,0,0,0,0,1],
            [1,0,1,0,0,0,1,1,1,0,1,1,0,0,1],
            [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
        ]
        
        self.player_x, self.player_y = 1, 1
        
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
        
        self.state_size = self.GRID_WIDTH * self.GRID_HEIGHT * self.GRID_WIDTH * self.GRID_HEIGHT
        self.action_size = len(self.actions)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        self.reset()
    
    def reset(self):
        self.player_x, self.player_y = 1, 1
        self.coin_x, self.coin_y = self._spawn_coin()
        self.coins_collected = 0
        self.moves_count = 0
        self.done = False
        return self._get_state()
    
    def _spawn_coin(self):
        while True:
            x = random.randint(0, self.GRID_WIDTH - 1)
            y = random.randint(0, self.GRID_HEIGHT - 1)
            if self.LEVEL_MAP[y][x] == 0 and (x, y) != (self.player_x, self.player_y):
                return x, y
    
    def _get_state(self):
        p_idx = self.player_y * self.GRID_WIDTH + self.player_x
        c_idx = self.coin_y * self.GRID_WIDTH + self.coin_x
        return p_idx * (self.GRID_WIDTH * self.GRID_HEIGHT) + c_idx
    
    def step(self, action):
        if self.done:
            return self._get_state(), 0.0, True
        
        dy, dx = self.actions[action]
        new_x = self.player_x + dx
        new_y = self.player_y + dy
        
        reward = -0.1
        
        if (0 <= new_x < self.GRID_WIDTH and 
            0 <= new_y < self.GRID_HEIGHT and 
            self.LEVEL_MAP[new_y][new_x] == 0):
            
            self.player_x, self.player_y = new_x, new_y
            self.moves_count += 1
            
            if self.player_x == self.coin_x and self.player_y == self.coin_y:
                reward = 10.0
                self.coins_collected += 1
                self.coin_x, self.coin_y = self._spawn_coin()
                
                if self.coins_collected >= 10:
                    reward += 50.0
                    self.done = True
        
        return self._get_state(), reward, self.done