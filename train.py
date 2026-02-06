import numpy as np
import random
import pickle
import matplotlib.pyplot as plt
from env import CoinCollectorEnv

def train_q_learning(env, episodes=8000, alpha=0.12, gamma=0.995,
                    epsilon_start=1.0, epsilon_min=0.02, epsilon_decay=0.9992):
    
    q_table = np.zeros((env.state_size, env.action_size))
    
    episode_rewards = []
    episode_lengths = []
    episode_coins = []
    
    epsilon = epsilon_start
    
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            if random.random() < epsilon:
                action = random.randint(0, env.action_size - 1)
            else:
                action = np.argmax(q_table[state])
            
            next_state, reward, done = env.step(action)
            total_reward += reward
            
            old_value = q_table[state, action]
            next_max = np.max(q_table[next_state])
            
            q_table[state, action] = old_value + alpha * (reward + gamma * next_max - old_value)
            
            state = next_state
        
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
        episode_rewards.append(total_reward)
        episode_lengths.append(env.moves_count)
        episode_coins.append(env.coins_collected)
        
        if ep % 500 == 0 or ep == episodes - 1:
            avg_reward  = np.mean(episode_rewards[-100:])
            avg_length  = np.mean(episode_lengths[-100:])
            avg_coins   = np.mean(episode_coins[-100:])
            print(f"Ep {ep:5d} | ε={epsilon:.3f} | "
                  f"coins={avg_coins:.1f} | moves={avg_length:.0f} | reward={avg_reward:.1f}")
    
    with open("q_table.pkl", "wb") as f:
        pickle.dump(q_table, f)
    print("Q-table saved → q_table.pkl")
    
    np.savez("training_stats.npz",
             rewards=episode_rewards,
             lengths=episode_lengths,
             coins=episode_coins)
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
    
    ax1.plot(episode_rewards, alpha=0.3, label="raw")
    ax1.plot(np.convolve(episode_rewards, np.ones(100)/100, mode='valid'), label="avg 100")
    ax1.set_title("Total reward per episode")
    ax1.legend(); ax1.grid(True)
    
    ax2.plot(episode_lengths, alpha=0.3)
    ax2.plot(np.convolve(episode_lengths, np.ones(100)/100, mode='valid'), label="avg 100")
    ax2.set_title("Moves per episode")
    ax2.legend(); ax2.grid(True)
    
    ax3.plot(episode_coins, alpha=0.3)
    ax3.axhline(10, color='green', linestyle='--', label="target")
    ax3.set_title("Coins collected per episode")
    ax3.legend(); ax3.grid(True)
    
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    plt.close()
    print("Training plots saved → training_curves.png")
    
    return q_table


if __name__ == "__main__":
    env = CoinCollectorEnv(seed=42)   
    print("Starting training...\n")
    train_q_learning(env)
    print("\nTraining finished.")