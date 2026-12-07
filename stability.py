from in_sample import compute_in_sample_stability
from out_sample import compute_out_sample_stability
from GenBinomialDemand import *
from reduceTree import *

total_demand = [1000, 500] # Total possible demand for every item
success_prob = [0.1, 0.3] # chance of each unit being bought

seed = 301286
in_scen = 2
max_scen = 1000
large_scen = 100000

n_in, _ = compute_in_sample_stability(total_demand, success_prob, in_scen, max_scen, thres=10 ** -2)
n_out, _ = compute_out_sample_stability(total_demand, success_prob, in_scen, max_scen, large_scen, thres=10 ** -4)
in_scen = max(n_in, n_out)

while n_in != n_out:
    n_in, _ = compute_in_sample_stability(total_demand, success_prob, in_scen, max_scen, thres=10**-2)
    n_out, _ = compute_out_sample_stability(total_demand, success_prob, in_scen, max_scen, large_scen, thres=10 ** -4)
    in_scen = max(n_in, n_out)





