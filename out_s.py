from solvers import *

def out_sample(cost, selling_price, obj_val, in_scen, max_scen, thres, scen_tree, str):
    """Compute out-of-sample stability by comparing solutions on a larger scenario tree"""

    n_bins = in_scen

    while n_bins <= max_scen:

        if str == 'agg':

            obs = scen_tree.aggregate(n_bins)

        else:
            obs, _ = scen_tree.wasserstein_scen_red(n_bins, 100)

        pi = obs[-1, :]
        vals = obs[0:-1][0]

        obj_val_agg, _ = news_vendor_solver(cost, selling_price, pi, vals)

        # Compute stability metric
        stability_measure = abs(obj_val - obj_val_agg) / obj_val

        # Check stopping condition
        if stability_measure <= thres:
            print(f"Out-of-Sample Stability achieved at {n_bins} scenarios.")

            return n_bins, stability_measure

        n_bins += 1  # Increase scenario count

    print("Maximum reduced scenarios reached without full stability.")

    return n_bins, stability_measure


def out_sample_ato(cost, selling_price, G, work_time, time_a, obj_val, in_scen, max_scen, thres, scen_tree, str):
    """Compute out-of-sample stability by comparing solutions on a larger scenario tree"""

    n_bins = in_scen

    while n_bins <= max_scen:

        if str == 'agg':

            obs = scen_tree.aggregate(n_bins)

        else:
            obs, _ = scen_tree.wasserstein_scen_red(n_bins, 100)

        pi = obs[-1, :]
        vals = obs[0:-1, :].T

        obj_val_agg, _ = assembly_to_order_solver(cost, selling_price, G, work_time, time_a, pi, vals)

        # Compute stability metric
        stability_measure = abs(obj_val - obj_val_agg) / obj_val

        # Check stopping condition
        if stability_measure <= thres:
            print(f"Out-of-Sample Stability achieved at {n_bins} scenarios.")

            return n_bins, stability_measure

        n_bins += 1  # Increase scenario count

    print("Maximum reduced scenarios reached without full stability.")

    return n_bins, stability_measure


