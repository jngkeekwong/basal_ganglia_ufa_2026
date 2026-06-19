import random


class ABACorridor:
    """1D corridor environment with terminal ends and a terminal middle.

    States are integers 0..length-1. The two end positions (0 and length-1)
    and the middle position (length//2) are terminal. When `reward_A` is True
    the two end positions have `reward_value`; when False the middle position
    has `reward_value`. Start state is chosen randomly on each `reset()` from
    non-terminal positions.
    """

    def __init__(self, length=5, terminal_states=None, reward_map=None, slip_prob=0.0, reward_prob=1.0, reward_value=10.0):
        if length < 5 or length % 2 == 0:
            raise ValueError("ABACorridor requires an odd length >= 5")
        self.length = length
        self.actions = ['left', 'right']
        self.slip_prob = slip_prob
        self.reward_prob = reward_prob
        self.reward_right = True            # Using self.reward_right (instead of self.reward_A)to maintain consistency with TMaze
        self.reward_value = reward_value

        # All corridor positions as integers 0..length-1
        self.valid_locations = list(range(self.length))
        self.state_to_index = {loc: i for i, loc in enumerate(self.valid_locations)}
        self.valid_actions_mask = [self._valid_action_mask(state) for state in self.valid_locations]

        # optional reward_map for non-terminal states (unused here since all are terminal)
        self.reward_map = reward_map if reward_map else {}

        # Terminal states: all three positions. If a custom terminal_states dict
        # is provided use that; otherwise build defaults according to reward_A.
        self._custom_terminal_states = terminal_states is not None
        if terminal_states:
            self.terminal_states = terminal_states
        else:
            self._update_terminal_states()

        # start/state set on reset
        self.start = None
        self.state = None

    def reset(self):
        # optionally flip reward mapping each episode if not custom
        if not self._custom_terminal_states and random.random() < 0.5:
            self.reward_right = not self.reward_right
            self._update_terminal_states()

        # choose middle of either left or right arm as start
        mid = self.length // 2
        
        # Left arm: non-terminal states from 1 to mid-1
        left_nonterminals = mid - 1
        if left_nonterminals % 2 == 0:
            raise ValueError(f"ABACorridor with length {self.length} has {left_nonterminals} non-terminal states "
                             f"on the left arm (even). Cannot select a unique middle state. Use odd length >= 5.")
        # Right arm: non-terminal states from mid+1 to length-2
        right_nonterminals = self.length - mid - 2
        if right_nonterminals % 2 == 0:
            raise ValueError(f"ABACorridor with length {self.length} has {right_nonterminals} non-terminal states "
                             f"on the right arm (even). Cannot select a unique middle state. Use odd length >= 5.")
        
        # Middle of left arm: 1 + (mid-2)//2
        start_pos_left = 1 + (mid - 2) // 2
        # Middle of right arm: (mid+1) + (right_nonterminals-1)//2
        start_pos_right = mid + 1 + (right_nonterminals - 1) // 2
        
        self.start = random.choice([start_pos_left, start_pos_right])
        self.state = self.start

        return self.state

    def _update_terminal_states(self):
        # Terminal positions: two ends and the middle
        mid = self.length // 2
        if self.reward_right:
            self.terminal_states = {
                0: self.reward_value,
                mid: 0,
                self.length - 1: self.reward_value,
            }
        else:
            self.terminal_states = {
                0: 0,
                mid: self.reward_value,
                self.length - 1: 0,
            }
        # if self.reward_right:
        #     self.terminal_states = {
        #         0: self.reward_value,
        #         mid: -self.reward_value,
        #         self.length - 1: self.reward_value,
        #     }
        # else:
        #     self.terminal_states = {
        #         0: -self.reward_value,
        #         mid: self.reward_value,
        #         self.length - 1: -self.reward_value,
        #     }

    def _apply_action(self, state, action):
        if action == 'left':
            return max(state - 1, 0)
        elif action == 'right':
            return min(state + 1, self.length - 1)
        else:
            return state

    def _valid_action_mask(self, state):
        return [int(self._apply_action(state, action) != state) for action in self.actions]

    def step(self, action):
        # if already terminal, return terminal reward and done
        if self.state in self.terminal_states:
            reward = self.terminal_states.get(self.state, 0.0)
            return self.state, reward, True

        # Map integer actions to string actions
        if isinstance(action, int):
            action_map = {0: 'left', 1: 'right'}
            action = action_map.get(action, action)

        # Determine valid actions for the current state.
        mask = self.valid_actions_mask[self.state_index(self.state)]
        valid_actions = [self.actions[i] for i, allowed in enumerate(mask) if allowed]

        # Slip: with slip_prob choose a different valid action uniformly
        if self.slip_prob > 0 and valid_actions:
            if random.random() < self.slip_prob:
                other_actions = [a for a in valid_actions if a != action]
                if other_actions:
                    action = random.choice(other_actions)

        new_state = self._apply_action(self.state, action)
        # Update state
        if new_state in self.valid_locations:
            self.state = new_state
        else:
            new_state = self.state

        done = new_state in self.terminal_states
        # reward: terminal reward if terminal, otherwise from reward_map (default 0.0)
        if done:
            reward = self.terminal_states.get(new_state, 0.0)
        else:
            reward = self.reward_map.get(new_state, 0.0)

        return new_state, reward, done

    def state_index(self, state):
        return self.state_to_index[state]

    def index_state(self, idx):
        return self.valid_locations[idx]