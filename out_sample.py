from GenBinomialDemand import *
from solvers import *

def compute_out_sample_stability(total_demand, success_probs, in_obs, max_obs, large_scen, thres):
    """Compute out-of-sample stability by comparing solutions on a larger scenario tree"""

    k = in_obs

    news_vendor = GeneralBinomialModel(total_demand, success_probs, seed=301286)

    probs, obs = news_vendor.simulate_one_time_step(0, large_scen)
    obs = obs[0].T

    obj_val, _ = news_vendor_solver(cost=1, selling_price=10, pi=probs, vals=obs)

    while k <= max_obs:
        # Generate scenario trees
        news_vendor1 = GeneralBinomialModel(total_demand, success_probs, seed=301286)
        probs_1, obs_1 = news_vendor1.simulate_one_time_step(0, k)
        obs_1 = obs_1[0].T

        # Solve for scenario trees
        obj_val_1, _ = news_vendor_solver(cost=1, selling_price=10, pi=probs_1, vals=obs_1)

        # Compute stability metric
        stability_measure = abs(obj_val - obj_val_1) / obj_val

        # Check stopping condition
        if stability_measure <= thres:
            print(f"out-Sample Stability achieved at {k} scenarios.")

            return k, stability_measure

        k += 1  # Increase scenario count

    print("Maximum scenario reached without full stability.")
    return k, stability_measure

  