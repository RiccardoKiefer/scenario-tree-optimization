from scenarioTree import *

class RandomIntDemand(StochModel):
    def __init__(self, seed, max_demand, min_demand=None):
        """
        Random integer demand model.
        :param seed: Random seed for reproducibility.
        :param max_demand: Maximum possible demand for each item in a single period.
        :param min_demand: Minimum demand for each item in a single period, default = 0.
        """
        self.max_demand = max_demand
        self.min_demand = min_demand if min_demand is not None else [0] * len(self.max_demand)
        self.seed = seed

    def simulate_one_time_step(self, parent_node, n_children):
        """
        Generate demand scenarios using independent random integers.
        :param parent_node: (Unused in this method but part of the interface).
        :param n_children: Number of scenarios to generate.
        :return: Tuple (probs, obs), where:
                 - probs: A (1, n_children) array of normalized random integers.
                 - obs: A (len(max_demand), n_children) array of random integer observations.
        """
        np.random.seed(self.seed)  # Set the seed for reproducibility
        probs = np.ones(n_children) / n_children  # Equal probabilities for each scenario

        # Generate random integer probabilities and normalize them
        # raw_probs = np.random.rand(n_children)  # Random values
        # probs = raw_probs / raw_probs.sum()  # Normalize to sum to 1

        # Create the observation array with random integers
        obs = np.zeros((len(self.max_demand), n_children), dtype=int)

        for i in range(len(self.max_demand)):
            obs[i, :] = np.random.randint(self.min_demand[i], self.max_demand[i] + 1, n_children)

        return probs, obs