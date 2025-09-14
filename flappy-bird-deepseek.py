import pygame
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

# Inisialisasi Pygame
pygame.init()

# Konstanta game
WIDTH, HEIGHT = 400, 600
FPS = 60
GRAVITY = 0.25
FLAP_STRENGTH = -5
PIPE_SPEED = 3
PIPE_FREQUENCY = 1500  # milliseconds
BIRD_SIZE = 30
PIPE_WIDTH = 70
PIPE_GAP = 150
GROUND_HEIGHT = 100

# Warna
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
SKY_BLUE = (135, 206, 235)
GREEN = (0, 128, 0)
RED = (255, 0, 0)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)

# Setup direktori untuk menyimpan model dan hasil
MODEL_DIR = "flappy_models"
RESULTS_DIR = "training_results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Neural Network untuk DQN dengan optimasi
class DQN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc4 = nn.Linear(hidden_size // 2, output_size)
        
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# Experience Replay Buffer dengan prioritization
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0
        self.max_priority = 1.0
        
    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
        
        self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity
        
    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) == 0:
            return [], [], [], [], [], []
            
        priorities = self.priorities[:len(self.buffer)]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)
        
        states, actions, rewards, next_states, dones = zip(*samples)
        return states, actions, rewards, next_states, dones, indices, weights
        
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
        
    def __len__(self):
        return len(self.buffer)

# Agent DQN dengan Double DQN dan optimasi lainnya
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = PrioritizedReplayBuffer(50000)
        self.gamma = 0.99  # discount factor
        self.epsilon = 1.0  # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995  # Slower decay for more exploration
        self.batch_size = 64
        self.model = DQN(state_size, 128, action_size)
        self.target_model = DQN(state_size, 128, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0001, weight_decay=1e-5)
        self.update_target_network()
        self.best_score = -float('inf')
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss
        
        # Cuda jika tersedia
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.target_model.to(self.device)
        
        print(f"Using device: {self.device}")
    
    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())
    
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.model(state)
        return torch.argmax(q_values).item()
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
    
    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0
            
        states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(self.batch_size)
        
        if len(states) == 0:
            return 0
            
        states = torch.FloatTensor(np.array(states)).to(self.device)  # Convert to numpy array first
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)  # Convert to numpy array first
        dones = torch.FloatTensor(dones).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Double DQN
        current_q = self.model(states).gather(1, actions.unsqueeze(1))
        next_actions = self.model(next_states).max(1)[1].unsqueeze(1)
        next_q = self.target_model(next_states).gather(1, next_actions).squeeze(1)
        target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Hitung loss dengan prioritization
        loss = self.loss_fn(current_q.squeeze(), target_q)
        loss = (loss * weights).mean()
        
        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        self.optimizer.step()
        
        # Update priorities
        errors = torch.abs(current_q.squeeze() - target_q).detach().cpu().numpy()
        self.memory.update_priorities(indices, errors + 1e-6)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        return loss.item()
    
    def save(self, filename, score):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'score': score
        }, filename)
        
        # Update best score if current score is better
        if score > self.best_score:
            self.best_score = score
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'target_model_state_dict': self.target_model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'epsilon': self.epsilon,
                'score': score
            }, os.path.join(MODEL_DIR, "best_model.pth"))
    
    def load(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.target_model.load_state_dict(checkpoint['target_model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        return checkpoint['score']

# Game Flappy Bird dengan rendering yang lebih baik
class FlappyBird:
    def __init__(self, render=True):
        self.render = render
        if self.render:
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Flappy Bird DQN")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont('Arial', 24)
            
            # Load bird image
            self.bird_img = self.create_bird_image()
            
        self.reset()
        
    def create_bird_image(self):
        # Create a surface for the bird
        surf = pygame.Surface((BIRD_SIZE, BIRD_SIZE), pygame.SRCALPHA)
        
        # Draw bird body (yellow circle)
        pygame.draw.circle(surf, YELLOW, (BIRD_SIZE//2, BIRD_SIZE//2), BIRD_SIZE//2)
        
        # Draw bird eye
        pygame.draw.circle(surf, BLACK, (BIRD_SIZE//2 + 5, BIRD_SIZE//2 - 5), 3)
        
        # Draw bird beak
        pygame.draw.polygon(surf, ORANGE, [
            (BIRD_SIZE - 5, BIRD_SIZE//2),
            (BIRD_SIZE, BIRD_SIZE//2 - 5),
            (BIRD_SIZE, BIRD_SIZE//2 + 5)
        ])
        
        # Draw wing
        pygame.draw.ellipse(surf, WHITE, (5, BIRD_SIZE//2, 10, 8))
        
        return surf
        
    def reset(self):
        self.bird_y = HEIGHT // 2
        self.bird_velocity = 0
        self.score = 0
        self.pipes = []
        self.last_pipe = pygame.time.get_ticks()
        self.passed_pipes = set()
        self.game_over = False
        return self.get_state()
        
    def get_state(self):
        # Normalized state representation
        if not self.pipes:
            next_pipe = [WIDTH * 2, 0, WIDTH * 2, HEIGHT]
        else:
            next_pipe = self.pipes[0]
            for pipe in self.pipes:
                if pipe[0] + PIPE_WIDTH > BIRD_SIZE:
                    next_pipe = pipe
                    break
        
        # Find the next pipe after the current one
        next_next_pipe = None
        for pipe in self.pipes:
            if pipe[0] > next_pipe[0] + PIPE_WIDTH:
                next_next_pipe = pipe
                break
        
        if next_next_pipe is None:
            next_next_pipe = [WIDTH * 2, 0, WIDTH * 2, HEIGHT]
        
        state = [
            self.bird_y / HEIGHT,  # Bird y position
            self.bird_velocity / 10,  # Bird velocity
            (next_pipe[0] - BIRD_SIZE) / WIDTH,  # Next pipe x distance
            (next_pipe[1] + next_pipe[3]) / 2 / HEIGHT,  # Next pipe gap center
            (next_pipe[3] - next_pipe[1]) / HEIGHT,  # Next pipe gap size
            (next_next_pipe[0] - BIRD_SIZE) / WIDTH,  # Next next pipe x distance
            (next_next_pipe[1] + next_next_pipe[3]) / 2 / HEIGHT,  # Next next pipe gap center
        ]
        
        return np.array(state, dtype=np.float32)
        
    def step(self, action):
        # Action: 0 = do nothing, 1 = flap
        if action == 1:
            self.bird_velocity = FLAP_STRENGTH
            
        # Update bird position
        self.bird_velocity += GRAVITY
        self.bird_y += self.bird_velocity
        
        # Generate pipes
        current_time = pygame.time.get_ticks()
        if current_time - self.last_pipe > PIPE_FREQUENCY:
            pipe_gap_y = random.randint(150, HEIGHT - GROUND_HEIGHT - PIPE_GAP - 150)
            self.pipes.append([WIDTH, 0, PIPE_WIDTH, pipe_gap_y])  # Top pipe
            self.pipes.append([WIDTH, pipe_gap_y + PIPE_GAP, PIPE_WIDTH, HEIGHT - pipe_gap_y - PIPE_GAP])  # Bottom pipe
            self.last_pipe = current_time
            
        # Move pipes
        for pipe in self.pipes:
            pipe[0] -= PIPE_SPEED
            
        # Remove off-screen pipes
        self.pipes = [pipe for pipe in self.pipes if pipe[0] + pipe[2] > 0]
        
        # Check for score
        for pipe in self.pipes:
            pipe_id = id(pipe)
            if pipe[0] + PIPE_WIDTH < BIRD_SIZE and pipe_id not in self.passed_pipes and pipe[3] > HEIGHT / 2:  # Only count bottom pipes
                self.passed_pipes.add(pipe_id)
                self.score += 1
        
        # Check for collisions
        reward = 0.1  # Small reward for surviving
        done = False
        
        # Check if bird hit the ground or ceiling
        if self.bird_y > HEIGHT - GROUND_HEIGHT or self.bird_y < 0:
            reward = -10
            done = True
            self.game_over = True
            
        # Check if bird hit a pipe
        bird_rect = pygame.Rect(BIRD_SIZE, self.bird_y, BIRD_SIZE, BIRD_SIZE)
        for pipe in self.pipes:
            pipe_rect = pygame.Rect(pipe[0], pipe[1], pipe[2], pipe[3])
            if bird_rect.colliderect(pipe_rect):
                reward = -10
                done = True
                self.game_over = True
                break
                
        # Additional reward for passing through a pipe
        if self.score > len(self.passed_pipes) / 2:  # Each pipe pair gives 1 point
            reward = 5
            
        # Reward for getting closer to the pipe gap
        if not done and len(self.pipes) > 0:
            next_pipe = self.pipes[0]
            gap_center = (next_pipe[1] + next_pipe[3]) / 2
            distance_to_gap = abs(self.bird_y - gap_center) / HEIGHT
            reward += 0.5 * (1 - distance_to_gap)  # Reward for being close to gap center
                
        return self.get_state(), reward, done
        
    def render(self, episode=None, epsilon=None, score=None):
        if not self.render:
            return
            
        self.screen.fill(SKY_BLUE)
        
        # Draw pipes
        for pipe in self.pipes:
            pygame.draw.rect(self.screen, GREEN, pipe)
            
        # Draw ground
        pygame.draw.rect(self.screen, (222, 184, 135), (0, HEIGHT - GROUND_HEIGHT, WIDTH, GROUND_HEIGHT))
        
        # Draw bird with rotation based on velocity
        bird_rotation = -self.bird_velocity * 2
        rotated_bird = pygame.transform.rotate(self.bird_img, bird_rotation)
        bird_rect = rotated_bird.get_rect(center=(BIRD_SIZE + BIRD_SIZE//2, int(self.bird_y)))
        self.screen.blit(rotated_bird, bird_rect)
        
        # Draw score
        score_text = self.font.render(f"Score: {self.score}", True, BLACK)
        self.screen.blit(score_text, (10, 10))
        
        if episode is not None:
            episode_text = self.font.render(f"Episode: {episode}", True, BLACK)
            self.screen.blit(episode_text, (10, 40))
            
        if epsilon is not None:
            epsilon_text = self.font.render(f"Epsilon: {epsilon:.4f}", True, BLACK)
            self.screen.blit(epsilon_text, (10, 70))
            
        if score is not None:
            best_score_text = self.font.render(f"Best: {score}", True, BLACK)
            self.screen.blit(best_score_text, (10, 100))
        
        pygame.display.flip()
        self.clock.tick(FPS)

# Fungsi untuk menampilkan grafik hasil pelatihan
def plot_training_results(scores, epsilons, losses, rewards):
    # Set font to avoid warnings
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    plt.figure(figsize=(15, 10))
    
    # Plot scores
    plt.subplot(2, 2, 1)
    plt.plot(scores)
    plt.title('Scores per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    
    # Plot moving average of scores
    if len(scores) > 100:
        moving_avg = np.convolve(scores, np.ones(100)/100, mode='valid')
        plt.plot(range(99, len(scores)), moving_avg, 'r-', label='Moving Avg (100)')
        plt.legend()
    
    # Plot epsilon
    plt.subplot(2, 2, 2)
    plt.plot(epsilons)
    plt.title('Epsilon per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Epsilon')
    
    # Plot losses
    plt.subplot(2, 2, 3)
    plt.plot(losses)
    plt.title('Loss per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    if any(l > 0 for l in losses):  # Only use log scale if there are positive values
        plt.yscale('log')  # Use log scale for better visualization
    
    # Plot rewards
    plt.subplot(2, 2, 4)
    plt.plot(rewards)
    plt.title('Rewards per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    
    plt.tight_layout()
    
    # Simpan grafik
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(os.path.join(RESULTS_DIR, f'training_results_{timestamp}.png'))
    plt.close()

# Fungsi utama
def main():
    # Inisialisasi game dan agent
    render_training = False  # Set to False to speed up training
    game = FlappyBird(render=render_training)
    state_size = 7  # Updated state size
    action_size = 2
    agent = DQNAgent(state_size, action_size)
    
    # Variabel untuk pelatihan
    episodes = 0
    max_episodes = 10000
    total_steps = 0
    training_scores = []
    training_epsilons = []
    training_losses = []
    training_rewards = []
    
    # Load model jika ada
    best_model_path = os.path.join(MODEL_DIR, "best_model.pth")
    if os.path.exists(best_model_path):
        try:
            best_score = agent.load(best_model_path)
            print(f"Loaded best model with score: {best_score}")
        except:
            print("Could not load model, starting from scratch")
    
    # Training loop
    running = True
    while running and episodes < max_episodes:
        state = game.reset()
        done = False
        episode_reward = 0
        episode_loss = 0
        step_count = 0
        
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    done = True
            
            if not running:
                break
                
            # Agent mengambil aksi
            action = agent.act(state)
            
            # Eksekusi aksi di environment
            next_state, reward, done = game.step(action)
            episode_reward += reward
            
            # Simpan experience
            agent.remember(state, action, reward, next_state, done)
            
            # Train agent
            loss = agent.replay()
            if loss:
                episode_loss += loss
                
            state = next_state
            total_steps += 1
            step_count += 1
            
            # Update target network secara periodic
            if total_steps % 1000 == 0:
                agent.update_target_network()
                
            # Render game (opsional, bisa dimatikan untuk mempercepat training)
            if render_training and episodes % 10 == 0:
                game.render(episode=episodes, epsilon=agent.epsilon, score=agent.best_score)
        
        if not running:
            break
            
        # Simpan statistik episode
        training_scores.append(game.score)
        training_epsilons.append(agent.epsilon)
        training_losses.append(episode_loss / max(step_count, 1))
        training_rewards.append(episode_reward)
        
        # Simpan model secara periodic
        if episodes % 100 == 0:
            model_path = os.path.join(MODEL_DIR, f"model_episode_{episodes}.pth")
            agent.save(model_path, game.score)
            
        # Print progress
        if episodes % 10 == 0:
            print(f"Episode: {episodes}, Score: {game.score}, Epsilon: {agent.epsilon:.4f}, Best Score: {agent.best_score}")
            
        episodes += 1
        
        # Render demo setiap 100 episode
        if not render_training and episodes % 100 == 0:
            demo_game = FlappyBird(render=True)
            demo_state = demo_game.reset()
            demo_done = False
            demo_score = 0
            
            while not demo_done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        demo_done = True
                
                if not running:
                    break
                    
                # Agent mengambil aksi
                demo_action = agent.act(demo_state)
                
                # Eksekusi aksi di environment
                demo_next_state, demo_reward, demo_done = demo_game.step(demo_action)
                demo_score = demo_game.score
                
                demo_state = demo_next_state
                
                # Render game
                demo_game.render(episode=episodes, epsilon=agent.epsilon, score=agent.best_score)
                
                # Batasi FPS untuk demo
                pygame.time.Clock().tick(30)
            
            print(f"Demo Score: {demo_score}")
    
    # Setelah selesai pelatihan
    pygame.quit()
    
    # Plot hasil pelatihan
    plot_training_results(training_scores, training_epsilons, training_losses, training_rewards)
    
    # Simpan data training
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    training_data = {
        "scores": training_scores,
        "epsilons": training_epsilons,
        "losses": training_losses,
        "rewards": training_rewards,
        "best_score": agent.best_score,
        "total_episodes": episodes,
        "total_steps": total_steps
    }
    
    with open(os.path.join(RESULTS_DIR, f'training_data_{timestamp}.json'), 'w') as f:
        json.dump(training_data, f)
    
    print(f"Training completed. Best score: {agent.best_score}")
    print(f"Results saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()