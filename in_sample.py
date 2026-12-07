from GenBinomialDemand import *
from solvers import *

def compute_in_sample_stability(total_demand, success_probs, in_scen, max_scen, thres):
    """Compute in-sample stability by increasing the number of scenarios"""

    k = in_scen

    while k <= max_scen:
        # Generate two independent scenario trees

        news_vendor1 = GeneralBinomialModel(total_demand, success_probs, seed=301286)
        news_vendor2 = GeneralBinomialModel(total_demand, success_probs, seed=302642)

        probs_1, obs_1 = news_vendor1.simulate_one_time_step(0, k)
        obs_1 = obs_1[0].T
        probs_2, obs_2 = news_vendor2.simulate_one_time_step(0, k)
        obs_2 = obs_2[0].T

        # Solve for both obsario trees
        obj_val_1, _ = news_vendor_solver(cost=1, selling_price=10, pi=probs_1, vals=obs_1)
        obj_val_2, _ = news_vendor_solver(cost=1, selling_price=10, pi=probs_2, vals=obs_2)

        # Compute stability metric
        stability_measure = abs(obj_val_1 - obj_val_2)/obj_val_1

        # Check stopping condition
        if stability_measure <= thres:
            print(f"In-Sample Stability achieved at {k} scenarios.")
            return k, stability_measure

        k += 1  # Increase scenario count

    print("Maximum scenarios reached without full stability.")
    return k, stability_measure
