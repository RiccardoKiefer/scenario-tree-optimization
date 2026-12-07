from GenBinomialDemand import *
from reduceTree import *
import gurobipy as gp
from gurobipy import GRB
from scenarioTree import *


# Define binomial demand model
total_demand = [1000000] # Total possible demand for every item
success_prob = [0.01] # chance of each unit being bought
seed = 301286
# seed = 302642

news_vendor = GeneralBinomialModel(total_demand, success_prob, seed)

# Create scenario tree
scen_tree = ScenarioTree(
    name="two_stage_ind_demand",
    branching_factors=[1000],
    len_vector=1,
    initial_value=[0],
    stoch_model=news_vendor
)

# Plot the scenario tree
scen_tree.plot()

probs = news_vendor.simulate_one_time_step(scen_tree.starting_node,scen_tree.n_scenarios)[0]
obs = news_vendor.simulate_one_time_step(scen_tree.starting_node,scen_tree.n_scenarios)[1][0]

cost = 1
selling_price = 10
pi = probs
vals = obs
n_scenarios = len(pi)
scenarios = range(n_scenarios)

# Model
m = gp.Model("newsvendor")

x = m.addVar(vtype=GRB.INTEGER, lb=0, name="X")
y = m.addVars(n_scenarios, vtype=GRB.INTEGER, lb=0, name="Y")

exp_val = gp.quicksum(pi[s] * y[s] for s in scenarios)
m.setObjective(
    selling_price * exp_val - cost * x,
    GRB.MAXIMIZE
)

for s in scenarios:
    m.addConstr(
        y[s] <= x
    )
    m.addConstr(
        y[s] <= vals[s]
    )

# Save model
# m.write("newsvendor.lp")

# Solve
m.optimize()

print(f"n_newspaper: {x.X}")


n_bins = 4
aggr_obs = scen_tree.aggregate(n_bins)

reduced = ReducedTree(aggr_obs)

# Create scenario tree
reduced = ScenarioTree(
    name="reduce_tree",
    branching_factors=[len(aggr_obs[0])],
    len_vector=1,
    initial_value=[0],
    stoch_model=reduced
)

reduced.plot()


cost = 1
selling_price = 10
pi = aggr_obs[-1,:]
vals = aggr_obs[0:-1][0]

n_scenarios = len(pi)
scenarios = range(n_scenarios)

# Model
m = gp.Model("newsvendor")

x = m.addVar(vtype=GRB.INTEGER, lb=0, name="X")
y = m.addVars(n_scenarios, vtype=GRB.INTEGER, lb=0, name="Y")

exp_val = gp.quicksum(pi[s] * y[s] for s in scenarios)
m.setObjective(
    selling_price * exp_val - cost * x,
    GRB.MAXIMIZE
)

for s in scenarios:
    m.addConstr(
        y[s] <= x
    )
    m.addConstr(
        y[s] <= vals[s]
    )

# Save model
# m.write("newsvendor.lp")

# Solve
m.optimize()

print(f"n_newspaper: {x.X}")