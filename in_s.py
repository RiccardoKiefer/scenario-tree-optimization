from solvers import *

def in_sample(cost, selling_price, in_scen, max_scen, thres, scen_tree1, scen_tree2, str):
    """Compute in-sample stability by increasing the number of scenarios"""

    n_bins = in_scen
    
    while n_bins <= max_scen:

        if str == 'agg':
            
            obs1 = scen_tree1.aggregate(n_bins)
            obs2 = scen_tree2.aggregate(n_bins)
            
        else:
            obs1, _ = scen_tree1.wasserstein_scen_red(n_bins, 100)
            obs2, _ = scen_tree2.wasserstein_scen_red(n_bins, 100)

        pi1 = obs1[-1, :]
        vals1 = obs1[0:-1][0]

        pi2 = obs2[-1, :]
        vals2 = obs2[0:-1][0]

        # Solve for both scenario trees
        obj_val_agg1, _ = news_vendor_solver(cost, selling_price, pi1, vals1)
        obj_val_agg2, _ = news_vendor_solver(cost, selling_price, pi2, vals2)

        # Compute stability metric
        stability_measure = abs(obj_val_agg1 - obj_val_agg2)/obj_val_agg1

        # Check stopping condition
        if stability_measure <= thres:
            print(f"In-Sample Stability achieved at {n_bins} scenarios.")
            return n_bins, stability_measure

        n_bins += 1  # Increase scenario count

    print("Maximum scenarios reached without full stability.")
    return n_bins, stability_measure


G = [[1, 1, 0],  # Item 0 needs components
     [1, 1, 1]]  # Item 1 needs components
work_time = [[0.5, 0.25, 0.25]] # Time required to produce each component per machine
time_a = [475]
def in_sample_ato(cost, selling_price, G, work_time, time_a, in_scen, max_scen, thres, scen_tree1, scen_tree2, str):
    """Compute in-sample stability by increasing the number of scenarios"""

    n_bins = in_scen

    while n_bins <= max_scen:

        if str == 'agg':

            obs1 = scen_tree1.aggregate(n_bins)
            obs2 = scen_tree2.aggregate(n_bins)

        else:
            obs1, _ = scen_tree1.wasserstein_scen_red(n_bins, 100)
            obs2, _ = scen_tree2.wasserstein_scen_red(n_bins, 100)

        pi1 = obs1[-1, :]
        vals1 = obs1[0:-1, :].T

        pi2 = obs2[-1, :]
        vals2 = obs2[0:-1, :].T

        # Solve for both scenario trees
        obj_val_agg1, _ = assembly_to_order_solver(cost, selling_price, G, work_time, time_a, pi1, vals1)
        obj_val_agg2, _ = assembly_to_order_solver(cost, selling_price, G, work_time, time_a, pi2, vals2)

        # Compute stability metric
        stability_measure = abs(obj_val_agg1 - obj_val_agg2) / obj_val_agg1

        # Check stopping condition
        if stability_measure <= thres:
            print(f"In-Sample Stability achieved at {n_bins} scenarios.")
            return n_bins, stability_measure

        n_bins += 1  # Increase scenario count

    print("Maximum scenarios reached without full stability.")
    return n_bins, stability_measure
