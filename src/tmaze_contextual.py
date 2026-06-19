import random
import numpy as np
import torch 
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.decomposition import PCA
from src.utils import state_to_onehot
from src.plot_func import smooth_data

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


def build_policy(num_states, num_actions, trans_prob=1.0):

    # Build policy matrix: shape (num_states, num_actions)
    policy = np.ones((num_states, num_actions)) * 0.0

    for i in [0, 1, 2]: # Stem (indices 0,1,2): force going up toward junction
        policy[i] = np.array([trans_prob, 1-trans_prob, 0, 0])  # up,down,left,right -> 'up' moves toward junction

    for i in [3]: # Junction (index 3): split left/right equally
        policy[i] = np.array([0, 0, 0.5, 0.5])  # left/right

    for i in [4, 5, 6, 7]: # Left arm before end (indices 4,5,6,7): force left
        policy[i] = np.array([0, 0, trans_prob, 1-trans_prob])  # left

    for i in [8, 9, 10, 11]: # Right arm before end (indices 8,9,10,11): force right
        policy[i] = np.array([0, 0, 1-trans_prob, trans_prob])  # right

    # Normalize (in case)
    policy = policy / policy.sum(axis=1, keepdims=True)

    return policy


def add_context_to_state(s_tensor, next_s_tensor, s_idx, context, only_at_start=False, cue_pattern=None):

    # Basic setup
    if cue_pattern is None:
        cue_left = torch.tensor([1.0, 0.0])  # e.g. for reward left
        cue_right = torch.tensor([0.0, 1.0])  # e.g. for reward right
        no_cue = torch.tensor([0.0, 0.0])

    if only_at_start:
        # Prepare model input with context only at start
        if s_idx == 0:
            if context:
                s_tensor = torch.cat([s_tensor, cue_right])
            else:
                s_tensor = torch.cat([s_tensor, cue_left])
            next_s_tensor = torch.cat([next_s_tensor, no_cue])
        else:
            s_tensor = torch.cat([s_tensor, no_cue])
            next_s_tensor = torch.cat([next_s_tensor, no_cue])

    else: 
        # Prepare model input with context provided throughout
        if context:
            s_tensor = torch.cat([s_tensor, cue_right])
            next_s_tensor = torch.cat([next_s_tensor, cue_right])
        else:
            s_tensor = torch.cat([s_tensor, cue_left])
            next_s_tensor = torch.cat([next_s_tensor, cue_left])

    return s_tensor, next_s_tensor


def masked_logits(q: torch.Tensor, mask: torch.Tensor):
    """
    q: tensor shape (n_actions,)
    mask: bool tensor shape (n_actions,) True=allowed
    returns: logits where invalid positions are VERY_NEG
    """
    # mask is boolean; convert to same device and dtype as q
    # mask = mask.to(q.device)
    # we want invalid -> VERY_NEG
    inv_mask = ~mask
    logits = q.clone()
    if inv_mask.any():
        logits = logits.masked_fill(inv_mask, -1e9)
    return logits


def masked_softmax_sample(q: torch.Tensor, mask: torch.Tensor, temp: float = 1.0):
    """
    Sample from softmax over allowed actions only.
    q: (n_actions,)
    mask: boolean (n_actions,)
    """
    logits = masked_logits(q, mask)
    probs = F.softmax(logits / temp, dim=-1)
    # numerical safety: renormalize in case invalid positions were -inf -> 0
    probs = probs / probs.sum()
    a = int(torch.multinomial(probs, num_samples=1).item())
    return a, probs


def get_true_value(state_index, context, policy='random'):

    if policy == 'random':
        # True value function (random policy) for T-maze with contextual reward
        if context == 0:  # reward left
            true_values = {
                0: 0.0,   # (0,4)
                1: 0.0,   # (1,4)
                2: 0.0,   # (2,4)
                3: 0.0,   # (3,4)
                4: 0.0,   # (3,0)
                5: 10.0,  # (3,1) - rewarded
                6: 9.0,   # (3,2)
                7: 8.1,   # (3,3)
                8: -8.1,  # (3,5)
                9: -9.0,  # (3,6)
                10: -10.0,# (3,7) - non-rewarded
                11: 0.0   # (3,8)
            }
        elif context == 1:  # reward right
            true_values = {
                0: 0.0,   # (0,4)
                1: 0.0,   # (1,4)
                2: 0.0,   # (2,4)
                3: 0.0,   # (3,4)
                4: 0.0,   # (3,0)
                5: -10.0, # (3,1) - rewarded
                6: -9.0,  # (3,2)
                7: -8.1,  # (3,3)
                8: 8.1,   # (3,5)
                9: 9.0,   # (3,6)
                10: 10.0, # (3,7) - rewarded path
                11: 0.0   # (3,8)
            }

    return true_values.get(state_index, 0.0)


def append_vals(vals_pos_context_list, context, state_index, value):
    if not context and state_index == 1:        # stem, context 0 (reward left)
        vals_pos_context_list[0].append(value)
    elif not context and state_index == 5:      # left, context 0 (reward left)
        vals_pos_context_list[1].append(value)
    elif context and state_index == 1:          # stem, context 1 (reward right)
        vals_pos_context_list[2].append(value)
    elif context and state_index == 10:         # right, context 1 (reward right)
        vals_pos_context_list[3].append(value)


def append_hidden(hidden_pos_list, context_list, hidden, context, state_index, use_env='tmaze'):

    if use_env == 'tmaze':
        if state_index == 1:                    # stem
            hidden_pos_list[0].append(hidden)
            context_list[0].append(context)
        elif state_index == 3:                  # junction
            hidden_pos_list[1].append(hidden)
            context_list[1].append(context)
        elif state_index == 5:                  # left
            hidden_pos_list[2].append(hidden)
            context_list[2].append(context)
        elif state_index == 10:                 # right
            hidden_pos_list[3].append(hidden)
            context_list[3].append(context)
    elif use_env == 'aba':
        if state_index == 2:                    # start_pos left
            hidden_pos_list[0].append(hidden)
            context_list[0].append(context)
        elif state_index == 6:                  # start_pos right
            hidden_pos_list[1].append(hidden)
            context_list[1].append(context)
        elif state_index == 1:                  # left
            hidden_pos_list[2].append(hidden)
            context_list[2].append(context)
        elif state_index == 7:                  # right
            hidden_pos_list[3].append(hidden)
            context_list[3].append(context)


def plot_hidden_context(hidden_pos_list, context_list):
    positions = ['Stem', 'Junction', 'Left Arm', 'Right Arm']
    n = len(hidden_pos_list)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    axes = axes.flatten()

    for i, arr_list in enumerate(hidden_pos_list):
        ax = axes[i]         # top row, column i
        ax2 = axes[i + n]    # bottom row, column i
        print(f"Position {i+1}:", positions[i])

        hidden_array = np.array(arr_list)

        # Handle empty or too-small arrays: plot a single center point (0,0)
        if hidden_array.size == 0:
            # Dummy PCA so later code can read explained_variance_ratio_
            pca = type('P', (), {'explained_variance_ratio_': np.array([0.0, 0.0])})()
            hidden_pc1 = np.array([0.0])
            hidden_pc2 = np.array([0.0])
            context_array = np.asarray(context_list[i])
            # If no context info, mark the single centre point as context 0 so it gets plotted
            mask0 = np.array([True])
            mask1 = np.array([False])
        else:
            pca = PCA(n_components=2).fit(hidden_array)
            hidden_pc = pca.transform(hidden_array)
            hidden_pc1 = hidden_pc[:, 0]
            hidden_pc2 = hidden_pc[:, 1]

            context_array = np.asarray(context_list[i])
            mask0 = context_array == 0
            mask1 = context_array == 1

        # Plot on the specific subplot axis
        ax.scatter(hidden_pc1[mask0], hidden_pc2[mask0], c='orange', s=20, label='context 0', alpha=0.9)
        ax.scatter(hidden_pc1[mask1], hidden_pc2[mask1], c='tab:blue', s=20, label='context 1', alpha=0.9)
        ax.plot(hidden_pc1, hidden_pc2, color='gray', linewidth=0.6, alpha=0.6)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax.set_title(positions[i])
        ax.axis('equal')
        ax.grid(True)
        ax.legend()

        # Make same plot below, but color by time index
        sc = ax2.scatter(hidden_pc1, hidden_pc2, c=np.arange(hidden_pc1.shape[0]), cmap='viridis', s=20)
        ax2.plot(hidden_pc1, hidden_pc2, color='gray', linewidth=0.6, alpha=0.6)
        fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04, shrink=0.6, aspect=20) # , label='time index')
        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax2.set_title(positions[i])
        ax2.axis('equal')
        ax2.grid(True)

    # plt.tight_layout()
    plt.show()

    
def plot_hidden_context_single(hidden_pos_list, context_list, pos_list, episodes_list, episode_max=500, every_k=1, figsize=(3, 2.5), s=20, save_fig=False, save_path="../figures/fig6_hidden_trajectory.svg"):

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    every_k = max(1, int(every_k))
    hidden_array = np.array(hidden_pos_list)[::every_k]
    time_array = np.array(episodes_list)[::every_k]
    context_array = np.array(context_list)[::every_k]
    pos_array = np.array(pos_list)[::every_k]

    # Dimensionality reduction
    pca = PCA(n_components=2).fit(hidden_array)
    hidden_pc = pca.transform(hidden_array)
    hidden_pc1 = hidden_pc[:, 0]
    hidden_pc2 = hidden_pc[:, 1]
    mask1 = context_array == 1
    mask0 = context_array == 0
    unique_pos = np.unique(pos_array)
    valid_time_mask = time_array <= episode_max

    # Plot PC1, PC2, and time in 3D
    if unique_pos.size == 2:
        pos0, pos1 = unique_pos[0], unique_pos[1]
        mask_c1_p0 = mask1 & (pos_array == pos0)
        mask_c1_p1 = mask1 & (pos_array == pos1)
        mask_c0_p0 = mask0 & (pos_array == pos0)
        mask_c0_p1 = mask0 & (pos_array == pos1)
        ax.scatter(hidden_pc1[mask_c1_p1 & valid_time_mask], time_array[mask_c1_p1 & valid_time_mask], hidden_pc2[mask_c1_p1 & valid_time_mask], c='#17becf66', s=s, label='context A, pos L', alpha=0.8)
        ax.scatter(hidden_pc1[mask_c1_p0 & valid_time_mask], time_array[mask_c1_p0 & valid_time_mask], hidden_pc2[mask_c1_p0 & valid_time_mask], c='#ff7f0e66', s=s, label='context A, pos R', alpha=0.8)
        ax.scatter(hidden_pc1[mask_c0_p1 & valid_time_mask], time_array[mask_c0_p1 & valid_time_mask], hidden_pc2[mask_c0_p1 & valid_time_mask], c='#2ca02c59', s=s, label='context B, pos L', alpha=0.8)
        ax.scatter(hidden_pc1[mask_c0_p0 & valid_time_mask], time_array[mask_c0_p0 & valid_time_mask], hidden_pc2[mask_c0_p0 & valid_time_mask], c='#9467bd66', s=s, label='context B, pos R', alpha=0.8)

    else:
        # If position is constant (or not exactly two unique values), keep context-only labels.
        ax.scatter(hidden_pc1[mask1 & valid_time_mask], time_array[mask1 & valid_time_mask], hidden_pc2[mask1 & valid_time_mask], c='#ff7f0e66', s=s, label='context A', alpha=0.8)
        ax.scatter(hidden_pc1[mask0 & valid_time_mask], time_array[mask0 & valid_time_mask], hidden_pc2[mask0 & valid_time_mask], c='#9467bd66', s=s, label='context B', alpha=0.8)


    ax.plot(hidden_pc1[valid_time_mask], time_array[valid_time_mask], hidden_pc2[valid_time_mask], color='gray', linewidth=0.5, alpha=0.4)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_zlabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_ylabel('Time')

    # Move z-axis labels and ticks to the left edge
    ax.zaxis.set_label_position("lower")
    ax.zaxis.set_ticks_position("lower")

    ax.grid(True)
    ax.legend()

    # plt.tight_layout()
    if save_fig:
        plt.savefig(save_path)
    plt.show()


def plot_variation_values(vals_pos_context_list):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i, (vals_pos_context, ylims, title) in enumerate(zip(
            vals_pos_context_list,
            [(-10, 10), (None, None), (-10, 10), (None, None)],
            ["Variation in position 1,3 (stem) for context 0",
            "Variation in position 3,1 (left) for context 0",
            "Variation in position 1,3 (stem) for context 1",
            "Variation in position 3,7 (right) for context 1"])):
        axes[i].plot(vals_pos_context, marker='o')
        axes[i].set_title(title)
        axes[i].set_xlabel("Iteration")
        axes[i].set_ylabel("Value")
        if ylims is not None:
            axes[i].set_ylim(ylims)
        axes[i].grid(True)
    plt.tight_layout()
    plt.show()


def plot_final_values(env, model, only_at_start=True, append_states=True, plot_qvals=False, title="Value function", save_fig=False, save_path="../figures/final_values"):

    # After training, extract value estimates for all states
    num_states = len(env.valid_locations)
    traj_left, traj_right = [0, 1, 2, 3, 7, 6, 5], [0, 1, 2, 3, 8, 9, 10]
    val_lists = [[] for list_idx in range(4)]

    # multipler set to [1, 1] as only plotting optimal trajectories
    for list_idx, (context, traj) in enumerate(zip([0, 0, 1, 1], [traj_left, traj_right, traj_left, traj_right])):
    # for context, multiplier, traj in zip([0, 1], [-1, -1], [traj_right, traj_left]):

        # prev_h = torch.zeros(32)  # Reset hidden state for each context

        for idx in traj:

            s_tensor = state_to_onehot(idx, num_states)
            s_tensor, _ = add_context_to_state(s_tensor, torch.zeros([1]), idx, context, only_at_start=only_at_start)

            if append_states:
                # Append all previous states in trajectory
                if idx == 0:
                    s_input = s_tensor.clone()
                else:                
                    s_input = torch.vstack([s_input, s_tensor.clone()])
            else:
                s_input = s_tensor.clone()

            if plot_qvals:
                # Add action
                if idx in [0, 1, 2]:   # stem and junction
                    action = 0        # up
                elif idx in [3, 7, 6, 5] and context == 0: # left arm            
                    action = 2        # left
                elif idx in [3, 8, 9, 10] and context == 1: # right arm
                    action = 3        # right

                with torch.no_grad():
                    qvals, _ = model(s_input, h=None)
                    pred = qvals[action]

            else:
                with torch.no_grad():
                    pred, _ = model(s_input, h=None)
            val_lists[list_idx].append(pred.item())

        terminal_value = 10 if list_idx in [0, 3] else 0
        val_lists[list_idx].append(terminal_value)  # Append terminal reward

    # Plot values
    plt.figure(figsize=(3, 2))
    for list_idx in range(len(val_lists)):
        # plt.plot(val_lists[list_idx], 
        #          label=f"{'Reward Left' if list_idx in [0, 1] else 'Reward Right'}" " (" f"{'Left Turn' if list_idx in [0, 2] else 'Right Turn'}" ")")
        plt.plot(val_lists[list_idx], 
                label=f"{'Reward L' if list_idx in [0, 1] else 'Reward R'}" " (" f"{'Turn L' if list_idx in [0, 2] else 'Turn R'}" ")")
    plt.title(title)
    if plot_qvals:
        plt.title("Q-value for optimal policy")
    plt.xlabel("Position")
    plt.ylabel("Value")
    plt.legend()
    plt.grid()

    if save_fig and save_path:
        plt.savefig(f"{save_path}.svg")
        
    plt.show()

    return


def plot_final_mean_values(env, models, only_at_start=True, append_states=True, plot_qvals=False, title="Value function", save_fig=False, save_path="../figures/final_values"):
    """
    Plot mean and standard error of value estimates across multiple seeds.
    
    Args:
        env: environment object
        models: single model or list of models (one per seed)
        only_at_start: whether context is provided only at start
        append_states: whether to append previous states
        plot_qvals: whether to plot Q-values instead of values
        title: plot title
        save_fig: whether to save figure
        save_path: path to save figure
    """
    # Handle single model or list of models
    if not isinstance(models, list):
        models = [models]
    
    num_seeds = len(models)
    
    # After training, extract value estimates for all states
    num_states = len(env.valid_locations)
    traj_left, traj_right = [0, 1, 2, 3, 7, 6, 5], [0, 1, 2, 3, 8, 9, 10]
    
    # Store values for each seed and trajectory: val_lists_seeds[seed][list_idx] = list of values
    val_lists_seeds = []
    
    for seed_idx, model in enumerate(models):
        val_lists = [[] for list_idx in range(4)]

        # multipler set to [1, 1] as only plotting optimal trajectories
        for list_idx, (context, traj) in enumerate(zip([0, 0, 1, 1], [traj_left, traj_right, traj_left, traj_right])):

            for idx in traj:
                s_tensor = state_to_onehot(idx, num_states)
                s_tensor, _ = add_context_to_state(s_tensor, torch.zeros([1]), idx, context, only_at_start=only_at_start)

                if append_states:
                    # Append all previous states in trajectory
                    if idx == 0:
                        s_input = s_tensor.clone()
                    else:                
                        s_input = torch.vstack([s_input, s_tensor.clone()])
                else:
                    s_input = s_tensor.clone()

                if plot_qvals:
                    # Add action
                    if idx in [0, 1, 2]:   # stem and junction
                        action = 0        # up
                    elif idx in [3, 7, 6, 5] and context == 0: # left arm            
                        action = 2        # left
                    elif idx in [3, 8, 9, 10] and context == 1: # right arm
                        action = 3        # right

                    with torch.no_grad():
                        qvals, _ = model(s_input, h=None)
                        pred = qvals[action]

                else:
                    with torch.no_grad():
                        pred, _ = model(s_input, h=None)
                val_lists[list_idx].append(pred.item())

            # terminal_value = 10 if list_idx in [0, 3] else 0
            # val_lists[list_idx].append(terminal_value)  # Append terminal reward
        
        val_lists_seeds.append(val_lists)

    # Compute mean and standard error across seeds for each trajectory
    plt.figure(figsize=(3, 2))
    
    for list_idx in range(4):
        # Collect values from all seeds for this trajectory
        trajectory_values = [val_lists_seeds[seed_idx][list_idx] for seed_idx in range(num_seeds)]
        trajectory_values = np.array(trajectory_values)  # shape: (num_seeds, num_positions)
        
        # Compute mean and SEM
        mean_values = trajectory_values.mean(axis=0)
        if num_seeds > 1:
            sem_values = trajectory_values.std(axis=0, ddof=1) / np.sqrt(num_seeds)
        else:
            sem_values = np.zeros_like(mean_values)
        
        # Plot with error bars or filled standard error region
        x = np.arange(1, len(mean_values) + 1)
        label_text = f"{'Context L' if list_idx in [0, 1] else 'Context R'}" " (" f"{'Turn L' if list_idx in [0, 2] else 'Turn R'}" ")"
        colors = ['#17becf', '#ff7f0e', '#2ca02c', '#9467bd']

        # plt.errorbar(x, mean_values, yerr=sem_values, label=label_text, capsize=3, marker='o')        
        plt.plot(x, mean_values, label=label_text, marker='o', color=colors[list_idx])
        # plt.scatter([7], [10], color='black', s=30, zorder=5, marker='x')
        # plt.scatter([7], [0], color='gray', s=30, zorder=5, marker='x')
        plt.fill_between(x, mean_values - sem_values, mean_values + sem_values, alpha=0.2, color=colors[list_idx])

    # Plot true value function
    x2 = x[-4:]
    junc_val = 0.5 * 0.9 * 8.1
    true_values_high = [(0.9**3) * junc_val, (0.9**2) * junc_val, 0.9 * junc_val, junc_val, 8.1, 9, 10]
    true_values_low = [junc_val, 0, 0, 0]
    plt.plot(x, true_values_high, "k:", label="True value function", alpha=0.5)  # "k" means black, ":" means dotted    
    plt.plot(x2, true_values_low, "k:", alpha=0.5)  # "k" means black, "--" means dashed    

    plt.title(title)
    if plot_qvals:
        plt.title("Q-value for optimal policy")
    plt.xlabel("Position")
    plt.ylabel("Value")
    plt.ylim(-1.0, 11.0)
    plt.xlim(0.5, 7.5)
    plt.legend()
    plt.grid(True, alpha=0.5, linestyle='--')

    # Remove top and right spines
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if save_fig and save_path:
        plt.savefig(f"{save_path}.svg")
        
    plt.show()

    return


def plot_final_values_modular(env, model_pfc, model_str, only_at_start=True, append_states=True, title="Value function"):

    # After training, extract value estimates for all states
    num_states = len(env.valid_locations)
    traj_left, traj_right = [0, 1, 2, 3, 7, 6, 5], [0, 1, 2, 3, 8, 9, 10]
    dict_val = {0: [], 1: []}

    # multipler set to [1, 1] as only plotting optimal trajectories
    for context, multiplier, traj in zip([0, 1], [1, 1], [traj_left, traj_right]):
    # for context, multiplier, traj in zip([0, 1], [-1, -1], [traj_right, traj_left]):

        # prev_h = torch.zeros(32)  # Reset hidden state for each context

        for idx in traj:
            s_tensor = state_to_onehot(idx, num_states)
            next_s_tensor = state_to_onehot(idx + 1, num_states)
            s_tensor, next_s_tensor = add_context_to_state(s_tensor, next_s_tensor, idx, context, only_at_start=only_at_start)

            # Obtain reward signal
            if idx == 5 and context == 0:
                reward = 10.0
            elif idx == 10 and context == 0:
                reward = -10.0
            elif idx == 5 and context == 1:
                reward = -10.0
            elif idx == 10 and context == 1:
                reward = 10.0
            else:
                reward = 0.0
            
            if idx == 0:
                prev_reward = 0.0

            s_tensor_r = torch.cat([s_tensor, torch.tensor([prev_reward], dtype=torch.float32)], dim=0)
            next_s_tensor_r = torch.cat([next_s_tensor, torch.tensor([reward], dtype=torch.float32)], dim=0)
            prev_reward = reward

            if append_states:
                # Append all previous states in trajectory
                if idx == 0:
                    s_tensor_pfc = s_tensor_r.clone()
                    next_s_tensor_pfc = torch.vstack([s_tensor_r, next_s_tensor_r])
                else:                
                    s_tensor_pfc = torch.vstack([s_tensor_pfc, s_tensor_r.clone()])
                    next_s_tensor_pfc = torch.vstack([next_s_tensor_pfc, next_s_tensor_r])
            else:
                s_tensor_pfc = s_tensor_r.clone()

            # Compute target and prediction (PFC)
            with torch.no_grad():
                next_pred_pfc, next_h_pfc = model_pfc(next_s_tensor_pfc, h=None)

            pred_pfc, h_pfc = model_pfc(s_tensor_pfc, h=None)

            # Append hidden activity to state (for STR)
            s_tensor_str = torch.cat([s_tensor, h_pfc.detach().squeeze()])
            # next_s_tensor_str = torch.cat([next_s_tensor, next_h_pfc.squeeze()])

            # Compute target and prediction (STR)
            with torch.no_grad():
                pred_str, _ = model_str(s_tensor_str, h=None)
            dict_val[context].append(pred_str.item())

        dict_val[context].append(multiplier * 10)  # Append terminal reward

    # Plot values
    plt.figure(figsize=(4, 2.5))
    for context in dict_val:
        plt.plot(dict_val[context], label=f"Context {context} ({'Reward Left' if context==0 else 'Reward Right'})")
    plt.title(title)
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.legend()
    plt.grid()
    plt.show()

    return


def plot_maze_values(env, model, only_at_start=False, title="Value function", cmap="viridis", save_fig=False, save_path="../figures/tmaze_values"):

    # After training, extract value estimates for all states
    num_states = len(env.valid_locations)
    V = np.zeros((2, num_states))

    for context in [0, 1]:
        # prev_h = torch.zeros(32)  # Reset hidden state for each context

        for idx in range(num_states):
            s_tensor = state_to_onehot(idx, num_states)
            s_tensor, _ = add_context_to_state(s_tensor, torch.zeros([1]), idx, context, only_at_start=only_at_start)

            with torch.no_grad():
                next_pred, prev_h = model(s_tensor) # , prev_h)
                V[context][idx] = next_pred.item()

        # Assign value to terminal states
        terminal_items = list(env.terminal_states.items())
        terminal_state1, terminal_state2 = env.state_index(terminal_items[0][0]), env.state_index(terminal_items[1][0])
        if terminal_items[0][1] == -10:
            terminal_reward1, terminal_reward2 = 10 if context == 0 else -10, -10 if context == 0 else 10
        elif terminal_items[0][1] == 0:
            terminal_reward1, terminal_reward2 = 10 if context == 0 else 0, 0 if context == 0 else 10
        V[context][terminal_state1], V[context][terminal_state2] = terminal_reward1, terminal_reward2

    exclude_positions = list(env.terminal_states.keys())

    for context in [0, 1]:

        # Create full grid filled with NaN
        grid = np.full(env.size, np.nan, dtype=float)
        # Place values only at valid T-maze locations
        for idx, (r, c) in enumerate(env.valid_locations):
            if (r, c) in exclude_positions:
                continue
            grid[r, c] = V[context][idx]
        plt.figure(figsize=(4, 2))
        plt.title(title)
        im = plt.imshow(grid, origin='upper', aspect='equal', cmap=cmap, vmin=0, vmax=10)
        plt.colorbar(im, label='Value')
        plt.xlabel('Column')
        plt.ylabel('Row')
        plt.gca().invert_yaxis()
        # plt.xticks(np.arange(env.size[1]))
        plt.xticks(np.arange(1, 8))
        plt.yticks(np.arange(env.size[0]))
        plt.xlim(0.5, 7.5)
        
        # Overlay the T-maze structure (optional: draw boundaries)
        for (r, c) in env.valid_locations:
            if (r, c) in exclude_positions:
                continue
            plt.gca().add_patch(plt.Rectangle((c-0.5, r-0.5), 1, 1, fill=False, edgecolor='black'))
        plt.grid(False)
        
        if save_fig and save_path:
            plt.savefig(f"{save_path}_{context}.svg")
        
        plt.show()


def plot_per_episode(num_steps_list, window_size=1, plot_rewards=False):

    if plot_rewards:
        title_name = 'Rewards'
    else:
        title_name = 'Number of Steps'

    plt.figure(figsize=(8, 4))

    if window_size == 1:
        plt.plot(num_steps_list, marker='o')
        plt.title(f'{title_name} per Episode')
    else:
        # Smooth the line using a moving average
        # window_size = 10  # You can adjust the window size as needed
        smoothed = np.convolve(num_steps_list, np.ones(window_size)/window_size, mode='valid')
        plt.plot(smoothed, marker='o')
        plt.title(f'{title_name} per Episode (Smoothed: window size={window_size})')
    
    plt.xlabel('Episode')
    plt.ylabel(title_name)
    plt.grid(True)
    plt.show()


def plot_mean_per_episode(values_list, name='reward', xlim=500, ylims=None, window_length=1, show_se=True):

    # Plot mean ± SEM across seeds for values_episode_list
    # Add rectangular smoothing window option via `window_length` (1 = no smoothing)
    if name == 'reward':
        idx = 0
        # ylims = (-11, 11) if ylims is None else ylims
        ylims = (-1, 11) if ylims is None else ylims
    elif name == 'steps':
        idx = 1
        # ylims = (-1, 25) if ylims is None else ylims
        ylims = (-1, 40) if ylims is None else ylims

    values_episode_list = values_list[idx]
    arr = np.array([np.array(s) for s in values_episode_list])  # shape: (n_seeds, n_episodes)
    n_seeds, n_episodes = arr.shape

    smooth_arr = smooth_data(arr, window_length)
    mean_values = smooth_arr.mean(axis=0)
    sem_values = smooth_arr.std(axis=0, ddof=1) / np.sqrt(n_seeds)

    x = np.arange(1, n_episodes + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(x, mean_values, color='C0', label=f'Mean {name}')
    if show_se:
        plt.fill_between(x, mean_values - sem_values, mean_values + sem_values, color='C0', alpha=0.3, label='SEM')
    if name == 'steps':
        plt.axhline(7, color='red', linestyle=':', linewidth=1.5, alpha=0.5, label='Minimum')
    plt.xlabel('Episode')
    plt.ylabel(f'{name} per episode')
    plt.title(f'Mean {name} per episode ± SEM (across seeds)  -- window_length={window_length}')
    plt.xlim(1, xlim)
    plt.ylim(ylims)
    plt.grid(alpha=0.5)
    plt.legend()
    plt.show()


def plot_mean_per_episode_multi(values_lists, labels, colors=None, name='reward', xlim=500, ylims=None, window_length=1, show_se=True, title=None, save_fig=False, save_path="../figures/per_episode_multi", ax=None):
    
    if name == 'reward':
        idx = 0
        ylims = (-1, 11) if ylims is None else ylims
        ylabel = 'Reward per episode'
    elif name == 'steps':
        idx = 1
        ylims = (-1, 40) if ylims is None else ylims
        ylabel = 'Steps per episode'
    
    created_fig = False
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
        created_fig = True
    
    # Use a colormap for distinct colors
    if colors is None:
        colors = plt.cm.tab10(np.arange(len(values_lists)))
    
    for i, (values_list, label) in enumerate(zip(values_lists, labels)):
        values_episode_list = values_list[idx]
        arr = np.array([np.array(s) for s in values_episode_list])  # shape: (n_seeds, n_episodes)
        n_seeds, n_episodes = arr.shape
        
        # Use smooth_data function to handle 2D array smoothing properly
        smooth_arr = smooth_data(arr, window_length)
        mean_values = smooth_arr.mean(axis=0)
        sem_values = smooth_arr.std(axis=0, ddof=1) / np.sqrt(n_seeds)
        
        x = np.arange(1, n_episodes + 1)
        
        # Plot with distinct color
        color = colors[i]
        ax.plot(x, mean_values, color=color, label=label, linewidth=2.0)
        if show_se:
            ax.fill_between(x, mean_values - sem_values, mean_values + sem_values, 
                            color=color, alpha=0.15)
    
    if name == 'steps':
        ax.axhline(7, color='red', linestyle='--', linewidth=1.5, alpha=0.6)
    elif name == 'reward':
        ax.axhline(10, color='red', linestyle='--', linewidth=1.5, alpha=0.6)
        ax.axhline(9, color='green', linestyle='--', linewidth=1.5, alpha=0.6)
        ax.axhline(5, color='yellow', linestyle='--', linewidth=1.5, alpha=0.6)
    
    ax.set_xlabel('Episode')
    ax.set_ylabel(ylabel)
    
    if title is None:
        title = f'Mean {name} per episode ± SEM (window={window_length})'
    ax.set_title(title)
    
    ax.set_xlim(1, xlim)
    ax.set_ylim(ylims)
    ax.grid(alpha=0.5, linestyle='--')
    ax.legend(framealpha=0.95, loc='best')
    
    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
        
    if save_fig and save_path and created_fig:
        plt.savefig(save_path, format='svg')
        # plt.savefig(f"{save_path}.png")

    if created_fig:
        plt.show()