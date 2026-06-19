import torch
from torch import nn
import matplotlib.pyplot as plt
from src.utils import *


class FNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=32, output_dim=1, bias=True, nonlin=True):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_dim, bias=bias)
        self.relu = torch.nn.ReLU()
        # self.tanh = torch.nn.Tanh()
        self.fc2 = torch.nn.Linear(hidden_dim, output_dim, bias=bias)
        self.nonlin = nonlin

    def forward(self, x, h=None):
        x1 = self.fc1(x)
        self.z = x1.clone()
        h = self.relu(x1)
        # h = self.tanh(x1)
        if self.nonlin:
            x2 = self.fc2(h)
        else:
            x2 = self.fc2(x1)
        return x2.squeeze(), h


# Define a simple two-layer neural network for value approximation
class FNN_BG(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=32, output_dim=1, bias=True, nonlin=True, with_inhibition=True, 
                 input_weights='dist', output_weights='dist', dist_shape='normal', 
                 w_mean=1.0, w_std=0.5, wout_mean=None, wout_std=None, plot_weights=False):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_dim, bias=bias)
        self.fc0 = torch.nn.Linear(input_dim, hidden_dim, bias=bias)    # Inhibitory connections from FSIs
        self.relu = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(hidden_dim, output_dim, bias=bias)
        self.nonlin = nonlin
        self.with_inhibition = with_inhibition

        if wout_mean is None:
            wout_mean = w_mean
        if wout_std is None:
            wout_std = w_std

        if input_weights == 'default':
            # Use PyTorch's default initialization (Kaiming uniform for ReLU)
            pass   

        elif input_weights == 'dist':
            if dist_shape == 'normal':
                # Set weights to normal distribution around +1 for the first layer
                with torch.no_grad():
                    self.fc1.weight.data = torch.normal(mean=w_mean, std=w_std, size=self.fc1.weight.shape, device=self.fc1.weight.device, dtype=self.fc1.weight.dtype)
                    clamp_weights_nonnegative(self.fc1.weight)
                # Set weights to normal distribution around -1 for the inihibitory connections
                with torch.no_grad():
                    self.fc0.weight.data = torch.normal(mean=-w_mean, std=w_std, size=self.fc0.weight.shape, device=self.fc0.weight.device, dtype=self.fc0.weight.dtype)
                    clamp_weights_nonpositive(self.fc0.weight)

        if output_weights == 'plus_one_only':
            # Set all weights to +1 for the second layer
            with torch.no_grad():
                self.fc2.weight.data.fill_(1.0)   

        elif output_weights == 'plus_minus_one':
            # Set weights to +1 and -1 for the second layer
            with torch.no_grad():
                half = (self.fc2.weight.numel()) // 2
                self.fc2.weight.view(-1)[:half] = 1.0
                self.fc2.weight.view(-1)[half:] = -1.0 

        elif output_weights == 'dist_pos_only':
            if dist_shape == 'normal':
                # Set weights to normal distribution around +1 for the second layer
                with torch.no_grad():
                    self.fc2.weight.data = torch.normal(mean=wout_mean, std=wout_std, size=self.fc2.weight.shape, device=self.fc2.weight.device, dtype=self.fc2.weight.dtype)
                    clamp_weights_nonnegative(self.fc2.weight)

            if plot_weights:
                # Optional: visualize the weight initialization
                plt.figure(figsize=(10, 6))
                plt.hist(self.fc2.weight.view(-1).detach().cpu().numpy(), bins=40, alpha=0.6)
                plt.xlabel('Weight value')
                plt.ylabel('Frequency')
                plt.title('Distribution of fc2 Weights')
                plt.legend()
                plt.show()

        elif output_weights == 'dist':
            if dist_shape == 'normal':
                # Set weights to normal distributions around +1 and -1 for the second layer
                with torch.no_grad():
                    half = (self.fc2.weight.numel()) // 2
                    self.fc2.weight.view(-1)[:half] = torch.normal(mean=wout_mean, std=wout_std, size=(half,), device=self.fc2.weight.device, dtype=self.fc2.weight.dtype)
                    self.fc2.weight.view(-1)[half:] = torch.normal(mean=-wout_mean, std=wout_std, size=(self.fc2.weight.numel() - half,), device=self.fc2.weight.device, dtype=self.fc2.weight.dtype)

            if plot_weights:
                # Optional: visualize the weight initialization
                plt.figure(figsize=(10, 6))
                plt.hist(self.fc2.weight.view(-1)[:half].detach().cpu().numpy(), bins=20, alpha=0.6, label='Positive weights')
                plt.hist(self.fc2.weight.view(-1)[half:].detach().cpu().numpy(), bins=20, alpha=0.6, label='Negative weights', color='orange')
                plt.xlabel('Weight value')
                plt.ylabel('Frequency')
                plt.title('Distribution of fc2 Weights')
                plt.legend()
                plt.show()

        # Freeze the inhibitory layer to prevent updates
        for param in self.fc0.parameters():
            param.requires_grad = False

        # Freeze the second layer to prevent updates
        for param in self.fc2.parameters():
            param.requires_grad = False

    def forward(self, x, h=None):
        if self.with_inhibition:
            x = self.fc1(x) + self.fc0(x)       # Combine excitatory and inhibitory inputs
        else:
            x = self.fc1(x)                     # Only excitatory inputs
        self.z = x.clone()  # Store pre-activation for potential use in learning rules
        if self.nonlin:
            x = self.relu(x)
            self.h = x.clone()  # Store hidden layer activations for potential use in learning rules
        x = self.fc2(x)

        return x.squeeze(), h


class FNN_BGS(torch.nn.Module):
    """
    Collection of fully-separate action networks.
    - Each action has its own FNN_BG net (no shared parameters).
    - Forward can compute all actions or a subset.
    """
    def __init__(self, input_dim, hidden_dim=32, num_actions=4, bias=True, nonlin=True, with_inhibition=True, 
                 input_weights='dist', output_weights='dist', dist_shape='normal', # scale_weights=False,
                 w_mean=1.0, w_std=0.5, wout_mean=None, wout_std=None, plot_weights=False):        
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        # ModuleList of per-action networks
        self.action_nets = nn.ModuleList(
            [FNN_BG(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=1, bias=bias, nonlin=nonlin, with_inhibition=with_inhibition, 
                 input_weights=input_weights, output_weights=output_weights, dist_shape=dist_shape, # scale_weights=scale_weights,
                 w_mean=w_mean, w_std=w_std, wout_mean=wout_mean, wout_std=wout_std, plot_weights=plot_weights) 
             for _ in range(num_actions)]
        )

    def forward(self, x, actions=None, h=None):
        """
        Compute Q-values.
        - If actions is None: returns tensor (batch, num_actions) with all Q(s,a).
        - If actions is a sequence of action indices [a0, a1, ...]: returns (batch, len(actions))
          computing only those action-networks (more efficient for large num_actions).
        """
        # Assume batch size = 1 (i.e., online training)
        if actions is None:
            # compute all q-values: stack results from each network
            qvals = [net(x)[0] for net in self.action_nets] # extra [0] indexing to remove h
            q_all = torch.stack(qvals) # convert list to tensor
            return q_all, h
        else:
            # compute only requested actions
            qvals = [self.action_nets[a](x)[0] for a in actions]
            q_subset = torch.stack(qvals)
            return q_subset, h

    def q_for_action(self, x, a):
        """
        Compute Q(s,a) for a single action index a. Returns (batch,) tensor.
        """
        return self.action_nets[a](x)


def compute_custom_grads(model, x, y_true, y_pred, batch_size, action=None):

    with torch.no_grad():
        
        # Select the appropriate network and extract model attributes
        if isinstance(model, FNN_BGS):
            # For FNN_BGS, get the specific action network
            if action is None:
                raise ValueError("action parameter is required for FNN_BGS")
            net = model.action_nets[action]
        else:
            # For FNN_BG, use the model directly
            net = model

        # Reshape x and y_true if needed (to handle scalar case)
        if x.dim() == 1:
            x = x.unsqueeze(0)                         # shape (1, input_dim)
        if y_true.dim() == 0:
            y_true = y_true.unsqueeze(0).unsqueeze(0)  # shape (1, output_dim)

        # Compute dL_dy based on MSE loss
        dL_dy = y_pred - y_true           # shape (batch, out_dim)

        # Backprop through non-linearity (ReLU)
        if net.nonlin:
            nonlin_grad = (net.z > 0).float()  # shape (batch, hidden_dim)
        else:
            nonlin_grad = torch.ones_like(net.z)  # shape (batch, hidden_dim)

        # Compute dL/dh and dL/dz based on sign of output weights
        dL_dh = dL_dy @ torch.sign(net.fc2.weight)  # shape (batch, hidden_dim)
        # dL_dh = dL_dy @ net.fc2.weight  # compute exact gradients, using magnitude information 
        dL_dz = dL_dh * nonlin_grad

        # Compute dL/dw and dL/db (average over batch)
        grad_w1 = dL_dz.t() @ x / batch_size
        grad_b1 = dL_dz.mean(dim=0)  # shape (hidden_dim,)

        # Inject custom grads into fc1 parameters
        net.fc1.weight.grad = grad_w1
        net.fc1.bias.grad = grad_b1
        

def clamp_weights_nonnegative(weights):
    """Ensure weights stay >= 0."""
    with torch.no_grad():
        weights.clamp_(min=0.0)

def clamp_weights_nonpositive(weights):
    """Ensure weights stay <= 0."""
    with torch.no_grad():
        weights.clamp_(max=0.0)


class RNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=32, output_dim=1, bias=True, use_GRU=True):
        super().__init__()
        if use_GRU:
            self.rnn = torch.nn.GRU(input_dim, hidden_dim, bias=bias, batch_first=True)
        else:
            self.rnn = torch.nn.RNN(input_dim, hidden_dim, bias=bias, batch_first=True)
        self.fc = torch.nn.Linear(hidden_dim, output_dim, bias=bias)

    def forward(self, x, h=None):

        if h is None:
            h = torch.zeros(1, 1, self.rnn.hidden_size)

        if x.dim() == 1:
            x = x.unsqueeze(0).unsqueeze(0)  # (1, 1, input_dim)
        elif x.dim() == 2:
            x = x.unsqueeze(0)
        if h.dim() == 1:
            h = h.unsqueeze(0).unsqueeze(0)  # (1, 1, hidden_dim)
        if h.dim() == 2:
            h = h.unsqueeze(0)

        # x, h = self.rnn(x, h)
        # out = self.fc(x)

        x, _ = self.rnn(x, h)
        h = x[:, -1, :]         # obtain hidden state at last time step
        out = self.fc(h)

        return out.squeeze(), h
