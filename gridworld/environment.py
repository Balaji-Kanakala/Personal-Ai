ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")


class Environment:

    def __init__(self):
        self.size = 5
        self.start = (0, 0)
        self.goal = (0, 4)

        self.obstacles = [
            (1, 1),
            (2, 2),
            (3, 2),
            (0, 2)
        ]

        self.position = self.start
        self.total_reward = 0
        self.moves = 0
        self.done = False

    def reset(self):
        self.position = self.start
        self.total_reward = 0
        self.moves = 0
        self.done = False

        return self.get_state()

    def step(self, action):

        if self.done:
            return self.get_state(), 0, True

        x, y = self.position

        if action == "UP":
            x -= 1
        elif action == "DOWN":
            x += 1
        elif action == "LEFT":
            y -= 1
        elif action == "RIGHT":
            y += 1
        else:
            raise ValueError(f"Invalid action: {action!r}. Use one of {ACTIONS}")

        new_position = (x, y)

        if not (0 <= x < self.size and
                0 <= y < self.size):
            reward = -2

        elif new_position in self.obstacles:
            reward = -5

        else:
            self.position = new_position
            reward = -1

            if self.position == self.goal:
                reward = 10
                self.done = True

        self.total_reward += reward
        self.moves += 1

        return self.get_state(), reward, self.done

    def get_state(self):

        board = []

        for x in range(self.size):
            row = []

            for y in range(self.size):

                position = (x, y)

                if position == self.position:
                    cell = "agent"

                elif position == self.goal:
                    cell = "goal"

                elif position in self.obstacles:
                    cell = "obstacle"

                else:
                    cell = "empty"

                row.append(cell)

            board.append(row)

        return {
            "board": board,
            "size": self.size,
            "position": self.position,
            "reward": self.total_reward,
            "moves": self.moves,
            "done": self.done
        }

    def render(self):
        """Print the board to the terminal."""
        symbols = {"agent": "A", "goal": "G", "obstacle": "#", "empty": "."}
        for row in self.get_state()["board"]:
            print(" ".join(symbols[cell] for cell in row))
        print()
