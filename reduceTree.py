from scenarioTree import StochModel

class ReducedTree(StochModel):
    def __init__(self, red_scen):
        """
        Deterministic function to plot the reduced tree
        """
        self.red_scen = red_scen

    def simulate_one_time_step(self, parent_node, n_children):
        """
        Use observation and scenarios from the reduced tree to simulate one time step.
        """
        obs = self.red_scen[0:-1]
        probs = self.red_scen[-1]

        return probs, obs
