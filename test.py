# test.py
import pygame
import pickle
import time
from env import CoinCollectorEnv
import numpy as np

def play_with_agent(q_table, episodes=10, speed=6):
    pygame.init()
    
    TILE_SIZE = 40
    WIDTH = 15 * TILE_SIZE
    HEIGHT = 10 * TILE_SIZE
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("RL Agent – Coin Collector")
    
    WHITE = (240, 240, 240)
    BLUE  = (50, 100, 255)
    GOLD  = (255, 215, 0)
    GRAY  = (100, 100, 100)
    BLACK = (0, 0, 0)
    
    font = pygame.font.SysFont(None, 36)
    big_font = pygame.font.SysFont(None, 64)
    clock = pygame.time.Clock()
    
    env = CoinCollectorEnv()
    
    for game in range(1, episodes + 1):
        print(f"\nGame {game}/{episodes}")
        state = env.reset()
        done = False
        step_count = 0
        
        while not done:
            clock.tick(speed)  
            
            action = np.argmax(q_table[state])
            state, _, done = env.step(action)
            step_count += 1
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            
            screen.fill(WHITE)
            for y in range(env.GRID_HEIGHT):
                for x in range(env.GRID_WIDTH):
                    rect = pygame.Rect(x*TILE_SIZE, y*TILE_SIZE, TILE_SIZE, TILE_SIZE)
                    if env.LEVEL_MAP[y][x] == 1:
                        pygame.draw.rect(screen, GRAY, rect)
                    else:
                        pygame.draw.rect(screen, WHITE, rect)
                        pygame.draw.rect(screen, BLACK, rect, 1)
            
            pygame.draw.circle(screen, GOLD,
                              (env.coin_x*TILE_SIZE + TILE_SIZE//2,
                               env.coin_y*TILE_SIZE + TILE_SIZE//2),
                              TILE_SIZE//4)
            
            pygame.draw.rect(screen, BLUE,
                            (env.player_x*TILE_SIZE, env.player_y*TILE_SIZE,
                             TILE_SIZE, TILE_SIZE))
            
            score = font.render(f"Coins: {env.coins_collected}/10", True, BLACK)
            moves = font.render(f"Moves: {env.moves_count}", True, BLACK)
            game_info = font.render(f"Game {game}/{episodes}", True, BLACK)
            
            screen.blit(score, (10, 10))
            screen.blit(moves, (WIDTH - moves.get_width() - 10, 10))
            screen.blit(game_info, (10, 45))
            
            if done:
                msg = "YOU WIN!" if env.coins_collected >= 10 else "Timeout?"
                win_text = big_font.render(msg, True, BLACK)
                res_text = font.render(f"{env.moves_count} moves", True, BLACK)
                
                screen.blit(win_text, win_text.get_rect(center=(WIDTH//2, HEIGHT//2 - 20)))
                screen.blit(res_text, res_text.get_rect(center=(WIDTH//2, HEIGHT//2 + 40)))
                
                pygame.display.flip()
                time.sleep(2.5)
            
            pygame.display.flip()
    
    pygame.quit()
    print("\nAll test games finished.")


if __name__ == "__main__":
    try:
        with open("q_table.pkl", "rb") as f:
            q_table = pickle.load(f)
        print("Loaded q_table.pkl")
    except FileNotFoundError:
        print("Error: q_table.pkl not found. Run train.py first.")
        exit(1)
    
    play_with_agent(q_table, episodes=5, speed=6)   