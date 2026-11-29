import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

class DQN(nn.Module):
    def __init__(self, input_size=37, hidden_size=128, output_size=40):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, state):
        return self.network(state)

class ReplayMemory:
    def __init__(self, capacity=100000):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_valid_actions):
        self.memory.append((
            np.array(state, dtype=np.float32, copy=True),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32, copy=True),
            bool(done),
            list(next_valid_actions)
        ))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

    def state_dict(self):
        return list(self.memory)

    def load_state_dict(self, data):
        self.memory = deque(data, maxlen=self.memory.maxlen)

class DQNAgent:
    def __init__(self, input_size=37):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DQN(input_size=input_size).to(self.device)
        self.target_model = DQN(input_size=input_size).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0001)
        self.loss_function = nn.SmoothL1Loss()
        self.memory = ReplayMemory(capacity=100000)
        self.batch_size = 64
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.999995
        self.steps = 0
        self.target_update_frequency = 2000
        self.losses = []

    def select_action(self, state, valid_actions, explore=True):
        if not valid_actions:
            raise ValueError("No valid actions available")
        if explore and random.random() < self.epsilon:
            return random.choice(valid_actions)

        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            q_values = self.model(state)[0]
            action = max(valid_actions, key=lambda a: q_values[a].item())
        
        return action

    def remember(self, state, action, reward, next_state, done, next_valid_actions):
        self.memory.push(state, action, reward, next_state, done, next_valid_actions)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = self.memory.sample(self.batch_size)
        (states, actions, rewards, next_states, dones, next_valid_actions) = zip(*batch)

        states = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            online_q = self.model(next_states)
            action_mask = torch.full_like(online_q, float("-inf"))

            for i, valid in enumerate(next_valid_actions):
                if dones[i].item():
                    continue
                if not valid:
                    raise ValueError("Non-terminal transition has no valid actions")
                if any(a < 0 or a >= 40 for a in valid):
                    raise ValueError("Invalid action index")

                action_mask[i, valid] = 0.0

            next_actions = (online_q + action_mask).argmax(dim=1)
            target_q_values = self.target_model(next_states)
            next_q = target_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = (rewards + self.gamma * next_q * (1.0 - dones))

        loss = self.loss_function(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)

        self.optimizer.step()
        self.steps += 1
        self.losses.append(loss.item())

        if self.steps % self.target_update_frequency == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss.item()

    def save(self, path, episode=0, save_memory=True):
        checkpoint = {
            "model": self.model.state_dict(),
            "target": self.target_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps": self.steps,
            "episode": episode,
            "input_size": self.model.network[0].in_features,
            "python_random": random.getstate(),
            "numpy_random": np.random.get_state(),
            "torch_random": torch.get_rng_state().cpu().clone(),
        }

        if save_memory:
            checkpoint["memory"] = self.memory.state_dict()
        if torch.cuda.is_available():
            checkpoint["cuda_random"] = torch.cuda.get_rng_state_all()
        
        torch.save(checkpoint, path)

    def load(self, path, load_memory=True):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        saved_input_size = checkpoint.get("input_size", 30)
        current_input_size = self.model.network[0].in_features
    
        if saved_input_size != current_input_size:
            raise ValueError(
                f"Checkpoint input size is {saved_input_size}, "
                f"but agent expects {current_input_size}."
            )
    
        # Restore neural networks
        self.model.load_state_dict(checkpoint["model"])
        self.target_model.load_state_dict(checkpoint["target"])
    
        # Restore optimizer
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = float(checkpoint["epsilon"])
        self.steps = int(checkpoint["steps"])
    
        # Restore replay memory
        if load_memory and "memory" in checkpoint:
            self.memory.load_state_dict(checkpoint["memory"])
        
        # Restore random states safely
        if "python_random" in checkpoint:
            random.setstate(checkpoint["python_random"])
        if "numpy_random" in checkpoint:
            np.random.set_state(checkpoint["numpy_random"])
        if "torch_random" in checkpoint:
            rng_state = checkpoint["torch_random"]
    
            if isinstance(rng_state, np.ndarray):
                rng_state = torch.from_numpy(rng_state)
    
            rng_state = torch.as_tensor(rng_state, dtype=torch.uint8, device="cpu"
            )
    
            torch.set_rng_state(rng_state)
    
        if torch.cuda.is_available() and "cuda_random" in checkpoint:
            cuda_states = checkpoint["cuda_random"]
            torch.cuda.set_rng_state_all(cuda_states)
    
        self.target_model.eval()
    
        print("Checkpoint restored successfully.")
        print("Episode:", checkpoint.get("episode", 0))
        print("Training steps:", self.steps)
        print("Epsilon:", self.epsilon)
        print("Replay memory:", len(self.memory))
    
        return int(checkpoint.get("episode", 0))