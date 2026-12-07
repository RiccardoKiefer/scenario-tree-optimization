from scenarioTree import *

class GeneralBinomialModel(StochModel):
    def __init__(self, total_demand, success_probs, seed=None):
        """
        Binomial demand model.
        :param total_demand: Maximum possible demand for each item in a single period.
        :param success_probs: Probability of each item being demanded.
        :param seed: Random seed for reproducibility.
        """
        self.total_demand = total_demand
        self.success_probs = success_probs
        self.seed = seed

    def simulate_one_time_step(self, parent_node, n_children):
        """
        Generate demand scenarios using independent binomial distributions.
        :param parent_node: (Unused in this method but part of the interface).
        :param n_children: Number of scenarios to generate.
        :return: Tuple (probs, obs), where:
                 - probs: A (1, n_children) array of equal probabilities.
                 - obs: A (len(total_demand), n_children) array of binomially distributed observations.
        """
        np.random.seed(self.seed)  # Set the seed for reproducibility
        probs = np.ones(n_children) / n_children  # Equal probabilities for each scenario

        # Create an empty NumPy array to store observations
        obs = np.zeros((len(self.total_demand), n_children), dtype=int)

        # Fill the observation array with binomial samples
        for i in range(len(self.total_demand)):
            # Demand observations for every item i
            obs[i, :] = np.random.binomial(self.total_demand[i], self.success_probs[i], n_children)

        return probs, obs
