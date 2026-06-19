import random

class TMaze:
    def __init__(self, size=(4,9), start=(0,4), terminal_states=None, reward_map=None, slip_prob=0.0, reward_prob=1.0):
        self.size = size  # grid size for visualization only; valid states are the T-shape
        self.start = start
        self.state = start
        self.reward_right = True  # specify which side is the rewarded side
        self.terminal_states = terminal_states if terminal_states else {}
        self.reward_map = reward_map if reward_map else {}
        self.actions = ['up', 'down', 'left', 'right']
        self.slip_prob = slip_prob
        self.reward_prob = reward_prob
        # Define T-maze valid locations explicitly
        self.valid_locations = [
            (0, 4), (1, 4), (2, 4),          # stem
            (3, 4),                          # junction
            (3, 0), (3, 1), (3, 2), (3, 3),  # left arm
            (3, 5), (3, 6), (3, 7), (3, 8)   # right arm
        ]
        self.state_to_index = {loc: i for i, loc in enumerate(self.valid_locations)}
        self.valid_actions_mask = [
            [1, 0, 0, 0],  # (0,4) can only go up
            [1, 1, 0, 0],  # (1,4) can go up or down
            [1, 1, 0, 0],  # (2,4) can go up or down
            [0, 0, 1, 1],  # (3,4) can go left or right
            [0, 0, 1, 0],  # (3,0) can only go left
            [0, 0, 1, 1],  # (3,1) can go left or right
            [0, 0, 1, 1],  # (3,2) can go left or right
            [0, 0, 1, 1],  # (3,3) can go left or right
            [0, 0, 1, 1],  # (3,5) can go left or right
            [0, 0, 1, 1],  # (3,6) can go left or right
            [0, 0, 1, 1],  # (3,7) can go left or right
            [0, 0, 0, 1]   # (3,8) can only go right
        ]
    
    def reset(self):
        self.state = self.start
        # Switch reward side randomly at the end of an episode
        if random.random() < 0.5:
            self.reward_right = not self.reward_right
        return self.state

    def step(self, action):
        if self.state in self.terminal_states:
            return self.state, 0, True

        # Map integer actions to string actions
        if isinstance(action, int):
            action_map = {0: 'up', 1: 'down', 2: 'left', 3: 'right'}
            action = action_map.get(action, action)

        # Determine valid actions at current state
        mask = self.valid_actions_mask[self.state_index(self.state)]
        valid_actions = [self.actions[i] for i, m in enumerate(mask) if m]

        # With probability slip_prob, pick a different valid action (uniformly) than intended
        if self.slip_prob > 0 and valid_actions:
            if random.random() < self.slip_prob:
                other_actions = [a for a in valid_actions if a != action]
                if other_actions:
                    action = random.choice(other_actions)
        # if no alternative (only intended is valid), keep intended
        else:
            action = action

        r, c = self.state
        if action == 'up':
            r = min(r + 1, self.size[0] - 1)
        elif action == 'down':
            r = max(r - 1, 0)
        elif action == 'left':
            c = max(c - 1, 0)
        elif action == 'right':
            c = min(c + 1, self.size[1] - 1)
        new_state = (r, c)
        # Only update state if new_state is a valid T-maze location
        if new_state in self.valid_locations:
            self.state = new_state
        else:
            new_state = self.state  # stay in place if move is invalid

        # Reward logic
        reward = self.reward_map.get(new_state, 0.0)
        done = new_state in self.terminal_states
        if done:
            if self.reward_right:
                reward = self.terminal_states[new_state]
            if not self.reward_right:
                if self.terminal_states[(3, 0)] == -10:
                    reward = self.terminal_states[new_state] * -1     # if reward -10/+10 (left/right)
                if self.terminal_states[(3, 0)] == 0:
                    reward = 10 - self.terminal_states[new_state]     # if reward 0/10 (left/right)
        
        return new_state, reward, done

    def state_index(self, state):
        return self.state_to_index[state]

    def index_state(self, idx):
        return self.valid_locations[idx]    