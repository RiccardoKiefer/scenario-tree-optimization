from scenarioTree import *
from GenBinomialDemand import *
from reduceTree import *


total_demand = [1000000] # Total possible demand for every item
success_prob = [0.01] # chance of each unit being bought
seed = 301286
# seed = 302442

# news_vendor_rand = RandomIntDemand(seed, total_demand)
news_vendor_bin = GeneralBinomialModel(total_demand, success_prob, seed)

# Create scenario tree
scen_tree = ScenarioTree(
    name="two_stage_ind_demand",
    branching_factors=[10],
    len_vector=1,
    initial_value=[0,0],
    stoch_model=news_vendor_bin
)

scen_tree.plot()

target_size = 4

wass_red, min_dist = scen_tree.wasserstein_scen_red(target_size, 100)

reduce_tree = ReducedTree(wass_red)

# Create reduced scenario tree
reduced = ScenarioTree(
    name="reduce_tree",
    branching_factors=[len(wass_red[0])],
    len_vector=1,
    initial_value=[0],
    stoch_model=reduce_tree
)

reduced.plot()
print(min_dist)

cost = 1
selling_price = 10
pi = wass_red[-1,:]
vals = wass_red[0:-1][0]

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

print(f"n_neswpaper: {x.X}")