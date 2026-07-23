import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

class CustomerEnv:
    """
    Simulated MDP environment for customer marketing interventions.
    """
    def __init__(self, customer_df, regression_model, scaler, feature_cols=None):
        self.df = customer_df.copy()
        self.regression_model = regression_model
        self.scaler = scaler
        
        # We assume features are in order: [Recency, Frequency, Monetary, PC1, PC2]
        self.feature_cols = feature_cols if feature_cols is not None else ['Recency', 'Frequency', 'Monetary', 'PC1', 'PC2']
        
        # Action mappings:
        # 0 = No Action (cost $0, p = 0.30)
        # 1 = 10% Discount Coupon (cost $1, p = 0.55)
        # 2 = Free Premium Trial (cost $5, p = 0.75)
        self.action_costs = {0: 0.0, 1: 1.0, 2: 5.0}
        self.action_probs = {0: 0.30, 1: 0.55, 2: 0.75}
        self.prediction_cache = {}
        
    def step(self, unscaled_state, action):
        """
        Takes a step in the environment.
        unscaled_state: np.array of shape (5,) -> [Recency, Frequency, Monetary, PC1, PC2]
        action: int (0, 1, or 2)
        
        Returns:
            next_state_unscaled: np.array of shape (5,)
            reward: float
            purchase: int (1 if purchase occurred, else 0)
        """
        recency, frequency, monetary, pc1, pc2 = unscaled_state
        
        # Convert state array to tuple key to fetch prediction from cache
        state_key = (float(recency), float(frequency), float(monetary), float(pc1), float(pc2))
        
        if state_key in self.prediction_cache:
            pred_spend = self.prediction_cache[state_key]
        else:
            # Standardize state for the regression model
            state_scaled = self.scaler.transform(unscaled_state.reshape(1, -1))
            
            # Predict the next period spend using the Phase 2 regression model
            pred_spend = self.regression_model.predict(state_scaled)[0]
            pred_spend = max(0.0, float(pred_spend))
            self.prediction_cache[state_key] = pred_spend
        
        # Get action parameters
        p_purchase = self.action_probs[action]
        cost = self.action_costs[action]
        
        # Determine reward
        reward = (pred_spend * p_purchase) - cost
        
        # Simulate transition stochastically
        purchase = 1 if random.random() < p_purchase else 0
        
        # Update state features
        if purchase == 1:
            next_recency = 0.0  # Just purchased
            next_frequency = frequency + 1
            next_monetary = monetary + pred_spend
        else:
            next_recency = recency + 90.0  # Add one quarter (90 days) of inactivity
            next_frequency = frequency
            next_monetary = monetary
            
        # PC1 and PC2 remain unchanged (assuming stable category preferences)
        next_state_unscaled = np.array([next_recency, next_frequency, next_monetary, pc1, pc2], dtype=np.float64)
        
        return next_state_unscaled, reward, purchase

# Replay Buffer for DQN
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (np.array(state, dtype=np.float32),
                np.array(action, dtype=np.int64),
                np.array(reward, dtype=np.float32),
                np.array(next_state, dtype=np.float32),
                np.array(done, dtype=np.float32))
                
    def __len__(self):
        return len(self.buffer)

# Tabular Q-Learning Agent
class TabularQLearner:
    def __init__(self, n_states=8, n_actions=3, lr=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.05):
        self.q_table = np.zeros((n_states, n_actions))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.n_actions = n_actions
        
    def select_action(self, state_discrete):
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        return int(np.argmax(self.q_table[state_discrete]))
        
    def update(self, state_discrete, action, reward, next_state_discrete):
        best_next_action = np.argmax(self.q_table[next_state_discrete])
        td_target = reward + self.gamma * self.q_table[next_state_discrete, best_next_action]
        td_error = td_target - self.q_table[state_discrete, action]
        self.q_table[state_discrete, action] += self.lr * td_error
        
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
