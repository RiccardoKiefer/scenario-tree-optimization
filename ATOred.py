from GenBinomialDemand import *
from reduceTree import *
from scenarioTree import *

# Define binomial demand model
total_demand = [1000, 500] # Total possible demand for every item
success_prob = [0.1, 0.05] # chance of each unit being bought
# seed = 301286
seed = 302642

news_vendor = GeneralBinomialModel(total_demand, success_prob, seed)

# Create scenario tree
scen_tree = ScenarioTree(
    name="two_stage_ind_demand",
    branching_factors=[10],
    len_vector=1,
    initial_value=[0],
    stoch_model=news_vendor
)

# Plot the scenario tree
scen_tree.plot()

probs = news_vendor.simulate_one_time_step(scen_tree.starting_node,scen_tree.n_scenarios)[0]
obs = news_vendor.simulate_one_time_step(scen_tree.starting_node,scen_tree.n_scenarios)[1].T

# Given data
costs = [1, 1, 3]  # Component costs
selling_prices = [6, 8.5]  # Selling prices of final products
pi = probs  # Probability of each scenario
G = [[1, 1, 0],  # Item 0 needs components
     [1, 1, 1]]  # Item 1 needs components
work_time = [[0.5, 0.25, 0.25]] # Time required to produce each component per machine
time_a = [475]  # Time availability
vals = obs  # Demand values in scenarios

n_scenarios = len(pi)  # Number of scenarios
scenarios = range(n_scenarios)

n_components = len(costs)  # Number of components
components = range(n_components)

n_items = len(selling_prices)  # Number of items
items = range(n_items)

n_machines = len(work_time)  # Number of machines
machines = range(n_machines)

# Model
m = gp.Model("assembly_to_order")

# Variables
x = m.addVars(n_components, vtype=GRB.INTEGER, lb=0, name="X")  # Number of components produced
y = m.addVars(n_scenarios, n_items, vtype=GRB.INTEGER, lb=0, name="Y")  # Final product demand in each scenario

# Objective Function (Expected Profit Maximization)
m.setObjective(
    gp.quicksum(gp.quicksum(selling_prices[j] * y[s, j] for j in items) for s in scenarios) -
    gp.quicksum(costs[i] * x[i] for i in components),
    GRB.MAXIMIZE
)

# Constraints
# Machine time constraint
for k in machines:
    m.addConstr(
        gp.quicksum(work_time[k][i] * x[i] for i in components) <= time_a[k]
    )

# Assembly feasibility constraints (Fixed indexing issue)
for s in scenarios:
    for i in components:
        m.addConstr(gp.quicksum(G[j][i] * y[s, j] for j in items) <= x[i])

# Demand constraint
for s in scenarios:
    for j in items:
        m.addConstr(y[s, j] <= vals[s][j])

# Solve model
m.optimize()

# Display results
for i in components:
    print(f"Component {i}: {x[i].X}")

# for j in items:
#     for s in scenarios:
#         print(f"Item {j}, Scenario {s}: {y[s, j].X}/{vals[s][j]}")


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


# Given data
costs = [1, 1, 3]  # Component costs
selling_prices = [6, 8.5]  # Selling prices of final products
pi = aggr_obs[-1, :]  # Probability of each scenario
G = [[1, 1, 0],  # Item 0 needs components
     [1, 1, 1]]  # Item 1 needs components
work_time = [[0.5, 0.25, 0.25]] # Time required to produce each component per machine
time_a = [475]  # Time availability
vals = aggr_obs[0:-1, :].T  # Demand values in scenarios

n_scenarios = len(pi)  # Number of scenarios
scenarios = range(n_scenarios)

n_components = len(costs)  # Number of components
components = range(n_components)

n_items = len(G)  # Number of items
items = range(n_items)

n_machines = len(work_time)  # Number of machines
machines = range(n_machines)

# Model
m = gp.Model("assembly_to_order")

# Variables
x = m.addVars(n_components, vtype=GRB.INTEGER, lb=0, name="X")  # Number of components produced
y = m.addVars(n_scenarios, n_items, vtype=GRB.INTEGER, lb=0, name="Y")  # Final product demand in each scenario

# Objective Function (Expected Profit Maximization)
m.setObjective(
    gp.quicksum(gp.quicksum(selling_prices[j] * y[s, j] for j in items) for s in scenarios) -
    gp.quicksum(costs[i] * x[i] for i in components),
    GRB.MAXIMIZE
)

# Constraints
# Machine time constraint
for k in machines:
    m.addConstr(
        gp.quicksum(work_time[k][i] * x[i] for i in components) <= time_a[k]
    )

# Assembly feasibility constraints (Fixed indexing issue)
for s in scenarios:
    for i in components:
        m.addConstr(gp.quicksum(G[j][i] * y[s, j] for j in items) <= x[i])

# Demand constraint
for s in scenarios:
    for j in items:
        m.addConstr(y[s, j] <= vals[s][j])

# Solve model
m.optimize()

# Display results
for i in components:
    print(f"Component {i}: {x[i].X}")

for j in items:
    for s in scenarios:
        print(f"Item {j}, Scenario {s}: {y[s, j].X}/{vals[s][j]}")
