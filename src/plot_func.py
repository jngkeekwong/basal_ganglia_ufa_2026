import math
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({
    "svg.fonttype": "none",   # keep text editable
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Calibri", "Helvetica", "DejaVu Sans"],
    "font.size": 9, # 10,
    "axes.labelsize": 9, # 10,
    "xtick.labelsize": 7, # 8,
    "ytick.labelsize": 7, # 8,
    "legend.fontsize": 7, # 8,

    # Line and Marker Styles
    "lines.linewidth": 1.2,         # For 7-inch wide figures
    "lines.markersize": 4,          # Standardize marker size
    "axes.linewidth": 0.8,          # Thickness of the plot frame

    # Layout and Export
    "figure.constrained_layout.use": True, # Better than tight_layout
    "savefig.dpi": 300,                    # Minimum for raster (PNG/TIFF)
    "savefig.format": "svg",               # Default to vector format
    "savefig.bbox": "tight",               # Ensures nothing is cut off
    "axes.unicode_minus": False,           # Fixes hyphen issues in some fonts
})


def smooth_data(data, window_size):

    if window_size > 1:
        # Handle both 1D and 2D arrays
        # If 2D (n_seeds, n_episodes), smooth each seed independently
        if data.ndim == 2:
            kernel = np.ones(window_size) / window_size
            pad_size = window_size // 2
            smoothed_list = []
            
            for seed_data in data:
                padded = np.pad(seed_data, pad_size, mode='edge')
                smoothed = np.convolve(padded, kernel, mode='valid')
                
                # Handle size mismatch
                if len(smoothed) > len(seed_data):
                    smoothed = smoothed[:len(seed_data)]
                elif len(smoothed) < len(seed_data):
                    smoothed = np.pad(smoothed, (0, len(seed_data) - len(smoothed)), mode='edge')
                
                smoothed_list.append(smoothed)
            
            return np.array(smoothed_list)
        
        else:  # 1D array
            # 1. Create a symmetric kernel
            kernel = np.ones(window_size) / window_size
            
            # 2. Pad the data to remove the "drop-off" at the edges
            pad_size = window_size // 2
            padded_data = np.pad(data, pad_size, mode='edge')
            
            # 3. Convolve
            smoothed = np.convolve(padded_data, kernel, mode='valid')
            
            # 4. Handle potential size mismatch
            if len(smoothed) > len(data):
                smoothed = smoothed[:len(data)]
            elif len(smoothed) < len(data):
                smoothed = np.pad(smoothed, (0, len(data) - len(smoothed)), mode='edge')
                
            return smoothed
    
    else:
        return data.copy()


def plot_loss(losses, ylim=(0, 100)):

    plt.figure(figsize=(5, 2))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.ylim(ylim)
    # plt.title('Loss Curve')
    plt.show()


def plot_model_losses(model_losses, model_names, colors=None, show_error='sem', ylim_min=0, ylim_max=50, fig_size=(3, 2), save_fig=False, save_path='model_losses.svg'):
    plt.figure(figsize=fig_size)
    if colors is None:
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78']
    
    for i, seed_losses_list in enumerate(model_losses):
        # Convert to numpy array: shape [n_seeds, n_epochs]
        losses_array = np.array(seed_losses_list)
        
        # Compute mean and std across seeds
        mean_loss = losses_array.mean(axis=0)
        std_loss = losses_array.std(axis=0)
        n_seeds = losses_array.shape[0]
        sem_loss = std_loss / np.sqrt(n_seeds)  # Standard error of the mean
        
        # Plot mean
        epochs = np.arange(1, len(mean_loss) + 1)
        plt.plot(epochs, mean_loss, label=model_names[i], color=colors[i % len(colors)], linewidth=1.2)
        
        # Plot standard error band
        if show_error == 'sem':
            plt.fill_between(epochs, mean_loss - sem_loss, mean_loss + sem_loss, 
                            color=colors[i % len(colors)], alpha=0.2)
        elif show_error == 'std':
            plt.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, 
                            color=colors[i % len(colors)], alpha=0.2)

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    # plt.title('Training Loss Comparison', fontweight='bold', pad=15)
    plt.legend(frameon=True, loc='best', framealpha=0.9)
    plt.grid(True, alpha=0.5, linestyle='--')
    plt.ylim(ylim_min, ylim_max)
    
    # Remove top and right spines
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if save_fig:
        plt.savefig(save_path)
    plt.show()


def plot_data(X, Y, title_name, xlim_min=-1.5, xlim_max=1.5, ylim_min=-1.5, ylim_max=1.5, s=20, save_fig=False, save_path='data_plot.svg'):
    # Plot the data points
    plt.figure(figsize=(2, 2))
    plt.scatter(X[Y.squeeze() == 0, 0], X[Y.squeeze() == 0, 1], 
                color="#5E92B1", label='Value = 0', alpha=1.0, s=s, edgecolors='black', linewidth=0.5)
    plt.scatter(X[Y.squeeze() == 1, 0], X[Y.squeeze() == 1, 1], 
                color='#C73E1D', label='Value = 1', alpha=1.0, s=s, edgecolors='black', linewidth=0.5)
    plt.xlabel('$x_1$') # , fontweight='bold')
    plt.ylabel('$x_2$') # , fontweight='bold')
    plt.title(f"{title_name}", fontweight='bold', pad=15)
    plt.xlim(xlim_min, xlim_max)
    plt.ylim(ylim_min, ylim_max)
    plt.legend(frameon=True, loc='best', framealpha=0.9)
    plt.grid(True, alpha=0.5, linestyle='--')
    # Remove top and right spines
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if save_fig:
        plt.savefig(save_path)
    plt.show()


def plot_temperature_decay(T0s=(2.0, 8.0), decay=0.995, n_episodes=1000, figsize=(3, 2),
                           color="#8B5A2B", alphas=None, linewidth=2, save_fig=False, save_path='temperature_decay.svg'):
    """Plot exponential temperature decay curves for multiple initial T0 values.

    Args:
        T0s: iterable of initial temperatures.
        decay: multiplicative decay per episode.
        n_episodes: number of episodes to plot (1..n_episodes).
        figsize: figure size tuple.
        color: line color for all curves.
        alphas: list of alpha values (same length as T0s) or None to auto-generate.
        linewidth: line width for plots.
        save_fig: if True, save the figure to `save_path`.
        save_path: path to save the figure when `save_fig` is True.
    """
    n = np.arange(1, n_episodes + 1)
    T0s = list(T0s)
    if alphas is None:
        alphas = [0.5, 1.0]
        # alphas = np.linspace(0.4, 1.0, len(T0s))

    fig, ax = plt.subplots(figsize=figsize)
    for t0, a in zip(T0s, alphas):
        y = t0 * (decay ** n)
        ax.plot(n, y, label=f"T0 = {t0}", linewidth=linewidth, color=color, alpha=float(a))

    ax.set_xlabel("Episode")
    ax.set_ylabel("Temperature (T)")
    ax.set_xlim(1, n_episodes)
    ax.set_ylim(0.0, 10.5)
    ax.grid(True, alpha=0.5, linestyle='--')
    ax.legend(frameon=True, loc='best', framealpha=0.9)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    if save_fig:
        plt.savefig(save_path)
    plt.show()


def plot_temperature_prob_bars(low_probs=(0.25, 0.75), high_probs=(0.5, 0.5), labels=("Left", "Right"),
                              figsize=(2.5, 3), color="#8B5A2B", low_alpha=0.5, high_alpha=1.0,
                              ylabel='Probability', save_fig=False, save_path='temperature_bars.svg'):
    """Plot two stacked bar panels showing choice probabilities at low and high temperatures.

    Args:
        low_probs: tuple/list of two probabilities for the low-T panel.
        high_probs: tuple/list of two probabilities for the high-T panel.
        labels: labels for the two bars.
        figsize: figure size tuple.
        color: color for bars.
        low_alpha: alpha for low-T bars.
        high_alpha: alpha for high-T bars.
        ylabel: label for y-axis.
        save_fig: if True, save the figure to `save_path`.
        save_path: path to save the figure when `save_fig` is True.
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, sharey=True)

    axes[0].bar(labels, low_probs, color=[color, color], alpha=low_alpha)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel(ylabel)
    axes[0].set_title("Low T")

    axes[1].bar(labels, high_probs, color=[color, color], alpha=high_alpha)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel(ylabel)
    axes[1].set_title("High T")

    for ax in axes:
        ax.grid(True, alpha=0.5, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    if save_fig:
        plt.savefig(save_path)
    plt.show()



