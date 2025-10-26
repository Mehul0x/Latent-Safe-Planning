import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

class DQNNetwork(nn.Module):
    def __init__(self, frame_stack_num, num_actions):
        super(DQNNetwork, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(frame_stack_num, 6, kernel_size=7, stride=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 12, kernel_size=4),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4332, 64),  # Size calculated based on input transformations
            nn.ReLU(),
            nn.Linear(64, num_actions)
        )
    
    def forward(self, x):
        x = x.permute(0, 3, 1, 2)  # Change from NHWC to NCHW format
        x = self.conv_layers(x)
        return self.fc_layers(x)

class CarRacingDQNAgent:
    def __init__(
        self,
        action_space    = [
            (-1, 1, 0.2), (0, 1, 0.2), (1, 1, 0.2), #           Action Space Structure
            (-1, 1,   0), (0, 1,   0), (1, 1,   0), #        (Steering Wheel, Gas, Break)
            (-1, 0, 0.2), (0, 0, 0.2), (1, 0, 0.2), # Range        -1~1       0~1   0~1
            (-1, 0,   0), (0, 0,   0), (1, 0,   0)
        ],
        frame_stack_num = 3,
        memory_size     = 5000,
        gamma           = 0.95,  # discount rate
        epsilon         = 1.0,   # exploration rate
        epsilon_min     = 0.1,
        epsilon_decay   = 0.9999,
        learning_rate   = 0.001
    ):
        self.device          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_space    = action_space
        self.frame_stack_num = frame_stack_num
        self.memory          = deque(maxlen=memory_size)
        self.gamma           = gamma
        self.epsilon         = epsilon
        self.epsilon_min     = epsilon_min
        self.epsilon_decay   = epsilon_decay
        self.learning_rate   = learning_rate
        self.model           = self.build_model()
        self.target_model    = self.build_model()
        self.update_target_model()
        self.optimizer       = optim.Adam(self.model.parameters(), lr=self.learning_rate, eps=1e-7)
        self.criterion      = nn.MSELoss()

    def build_model(self):
        model = DQNNetwork(self.frame_stack_num, len(self.action_space))
        model = model.to(self.device)
        return model

    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def memorize(self, state, action, reward, next_state, done):
        # Find action index by comparing with action space
        action_index = None
        for i, a in enumerate(self.action_space):
            if np.allclose(action, np.array(a, dtype=np.float64)):
                action_index = i
                break
        assert action_index is not None, "Action not found in action space"
        self.memory.append((state, action_index, reward, next_state, done))

    def act(self, state):
        if np.random.rand() > self.epsilon:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(np.expand_dims(state, axis=0)).to(self.device)
                act_values = self.model(state_tensor)
                action_index = int(torch.argmax(act_values[0]).cpu().numpy())
        else:
            action_index = random.randrange(len(self.action_space))
        # Convert tuple action to numpy array for gymnasium
        return np.array(self.action_space[action_index], dtype=np.float64)

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
            
        minibatch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor(np.array([data[0] for data in minibatch])).to(self.device)
        actions = torch.LongTensor(np.array([data[1] for data in minibatch])).to(self.device)
        rewards = torch.FloatTensor(np.array([data[2] for data in minibatch])).to(self.device)
        next_states = torch.FloatTensor(np.array([data[3] for data in minibatch])).to(self.device)
        dones = torch.FloatTensor(np.array([data[4] for data in minibatch])).to(self.device)

        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))
        with torch.no_grad():
            max_next_q_values = self.target_model(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * max_next_q_values

        loss = self.criterion(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def load(self, name):
        self.model.load_state_dict(torch.load(name))
        self.update_target_model()

    def save(self, name):
        torch.save(self.target_model.state_dict(), name)