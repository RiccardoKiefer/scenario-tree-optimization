import gurobipy as gp
from gurobipy import GRB

# Given data
costs = [1, 1, 3]  # Component costs
selling_prices = [6, 8.5]  # Selling prices of final products
pi = [0.3, 0.1, 0.6]  # Probability of each scenario
G = [[1, 1, 0],  # Item 0 needs components
     [1, 1, 1]]  # Item 1 needs components
work_time = [[0.5, 0.25, 0.25]] # Time required to produce each component per machine
time_a = [475]  # Time availability
vals = [[100, 400],
        [90, 100],
        [80, 250]]  # Demand values in scenarios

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
