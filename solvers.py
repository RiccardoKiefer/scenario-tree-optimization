import gurobipy as gp
from gurobipy import GRB

def news_vendor_solver(cost, selling_price, pi, vals):

    n_scenarios = len(pi)
    scenarios = range(n_scenarios)

    # Model
    m = gp.Model("newsvendor")
    m.setParam('OutputFlag', 0)  # Suppress Gurobi output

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

    # Solve
    m.optimize()

    return m.ObjVal, x.X


def assembly_to_order_solver(costs, selling_prices, G, work_time, time_a, pi, vals):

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
    m.setParam('OutputFlag', 0)  # Suppress Gurobi output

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

    return m.ObjVal, {i: x[i].X for i in components}

