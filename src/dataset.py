import numpy as np
import torch
from torch import Tensor as tensor
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def train_test_split(X, Y, batch_size=1):

    trainingdataset = TensorDataset(X[:-1000], Y[:-1000])
    train_loader = DataLoader(dataset=trainingdataset, batch_size=batch_size, shuffle=False)

    testdataset = TensorDataset(X[-1000:], Y[-1000:])
    test_loader = DataLoader(dataset=testdataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def train_assign(X, Y, batch_size=1):
    dataset = TensorDataset(X, Y)
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader


def create_dataset(states, n_back, one_hot=True):
    """
    Get input and output 
    """
    if one_hot:
        states = F.one_hot(torch.from_numpy(states))
        states = tensor.numpy(states)

        x = [] # State sequences
        y = [] # Next states
        for i in range(0, len(states) - n_back):
            x.append(states[i:i+n_back, :].copy())
            y.append(states[i+n_back, :].copy())
    else:
        x = [] # State-action sequences
        y = [] # Next states
        for i in range(0, len(states) - n_back):
            x.append(states[i:i+n_back, ].copy())
            y.append(states[i+n_back, ].copy())
        
    X = tensor.float(torch.from_numpy(np.stack(x)))
    Y = tensor.float(torch.from_numpy(np.stack(y)))

    return X, Y


def sample_task_sa(task, n_steps=2001):
    """
    TODO
    NOTE: Different from setup in other project (action and reward shifted by one here)
    """
    # Initialise arrays 
    states = np.zeros(n_steps, int)
    actions = np.zeros(n_steps, int)
    rewards = np.zeros(n_steps, int)
    good_probs = np.zeros(n_steps, float)
    s = task.reset()

    # Sample states, actions and rewards based on task
    for i in range(n_steps):
        actions[i]  = task.sample_appropriate_action(s)
        s, r, g = task.step(actions[i], return_context=True)
        states[i] = s
        rewards[i] = r
        good_probs[i] = g

    return states, actions, rewards, good_probs


def create_dataset_sa(task, states, actions, n_back):
    """
    Get input and output
    """
    states = F.one_hot(torch.from_numpy(states), task.n_states) # *(torch.from_numpy(rewards))[:,None]
    actions = F.one_hot(torch.from_numpy(actions), task.n_actions)
    states_actions = torch.hstack([states, actions])
    states_actions = tensor.numpy(states_actions)

    x = [] # State-action sequences
    y = [] # Next states
    for i in range(0, len(states_actions) - n_back):
        x.append(states_actions[i:i+n_back, :].copy())
        y.append(states_actions[i+n_back, :task.n_states].copy())

    X = tensor.float(torch.from_numpy(np.stack(x)))
    Y = tensor.float(torch.from_numpy(np.stack(y)))

    return X, Y


# Spiral Classification
def make_spirals(n_samples=100, noise=0.1, n_rotations=2.0, seed=42):
    """
    Generate two-spiral classification problem.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate (default: 100)
    noise : float
        Standard deviation of Gaussian noise added to points (default: 0.1)
    n_rotations : float
        Number of full rotations (2π) for each spiral (default: 1.5)
        - 1.0 = easier (one full rotation)
        - 1.5 = medium difficulty
        - 2.0 = standard/harder (two full rotations)
    seed : int
        Random seed for reproducibility (default: 42)
    
    Returns:
    --------
    X : torch.Tensor
        Input matrix of shape (n_samples, 2)
    Y : torch.Tensor
        Output matrix of shape (n_samples, 1) with binary labels {0, 1}
    """
    np.random.seed(seed)
    n = n_samples // 2
    
    # Generate first spiral
    theta1 = np.linspace(0, n_rotations * 2 * np.pi, n)
    r1 = np.linspace(0.5, 2, n)
    x1 = r1 * np.cos(theta1) + noise * np.random.randn(n)
    y1 = r1 * np.sin(theta1) + noise * np.random.randn(n)
    
    # Generate second spiral (rotated by pi)
    theta2 = np.linspace(0, n_rotations * 2 * np.pi, n) + np.pi
    r2 = np.linspace(0.5, 2, n)
    x2 = r2 * np.cos(theta2) + noise * np.random.randn(n)
    y2 = r2 * np.sin(theta2) + noise * np.random.randn(n)
    
    # Combine
    X = np.vstack([np.column_stack([x1, y1]), np.column_stack([x2, y2])])
    Y = np.hstack([np.zeros(n), np.ones(n)]).reshape(-1, 1)
    
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
