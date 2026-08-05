import numpy as np
from scipy.stats import norm

def marginal_cost_normal(q, mus_S, sigmas_S, c_train, c_ph, c_truck):
    """
    Computes marginal expected cost at Q=q
    mus_S and sigmas_S must be AGGREGATED param vectors !
    """
    m_cost = c_train + (1-norm.cdf(q, mus_S[0], sigmas_S[0])) * (c_ph[0] - c_truck[0])
    for i in range(1, len(mus_S)):
        p = norm.cdf(q, mus_S[i-1], sigmas_S[i-1]) - norm.cdf(q, mus_S[i], sigmas_S[i])
        m_cost += p * (c_ph[i] - c_truck[i])
    return m_cost

def solve_normal(mus, sigmas, c_train, c_ph, c_truck, precision=0.0001):
    """
    Finds optimal train capacity using binary search over marginal costs
    Marginal costs start negative with q=0 and then increase with it
    """
    # Aggregated mu and sigma up to i (included)
    mus_S = [sum(mus[:i+1]) for i in range(len(mus))]
    sigmas_S = [np.sqrt(sum(sigmas[j]**2 for j in range(0, i+1))) for i in range(len(sigmas))]

    # Looking for marginal cost closest to 0
    highest_neg = 1
    lowest_pos = mus_S[-1]*2

    # Flag degenerate solutions (q<=0 or abnormally high)
    if marginal_cost_normal(highest_neg, mus_S, sigmas_S, c_train, c_ph, c_truck) > 0:
        raise Exception('Solver error on lower bound')
    if marginal_cost_normal(lowest_pos, mus_S, sigmas_S, c_train, c_ph, c_truck) < 0:
        raise Exception('Solver error on upper bound')

    while lowest_pos - highest_neg > precision:
        mid = (highest_neg + lowest_pos) / 2
        mid_cost = marginal_cost_normal(mid, mus_S, sigmas_S, c_train, c_ph, c_truck)
        if mid_cost < 0:
            highest_neg = mid
        else:
            lowest_pos = mid

    return mid

def solve_single_normal(mu, sigma, c_train, c_ph, c_truck):
    alpha = 1 - (c_train / (c_truck - c_ph))
    q = norm.ppf(alpha, mu, sigma)
    if q < 0:
        raise Exception('Negative standalone order quantity (q={}, mu={}, sigma={}, Ctrain={}, Cph={}, Ctruck={})'.format(q, mu, sigma, c_train, c_truck, c_ph))
    return q

def newsvendor(mu, sigma, co, cu):
    alpha = cu / (cu + co)
    q = norm.ppf(alpha, mu, sigma)
    if q < 0:
        raise Exception(
            'Negative standalone order quantity (q={}, mu={}, sigma={}, Co={}, Cu={})'.format(q, mu, sigma, co, cu))
    return q

def expected_cost(q, mus, sigmas, c_train, c_ph, c_truck, precision=0.1):
    """
    Computes expected cost following formula as in reference Latex
    EC(Q) = q*Ctrain + sum_i [Cph_i * integral_0^q P(Ai(t)) dt + Ctruck_i * integral_q^infty P(Ai(t))]
        with P(Ai(t)) = P(S_{i-1} <= t) - P(S_i <= t)
    Integrals over P(S_i <= t):
        precomputed for efficiency (sum_p_below_q and sum_p_above_q)
        approximated in steps of size param=precision (default 0.1)
        NOTE unit costs Cph and Ctruck must be weighted by the step size to keep scale
    """
    # Aggregated mu and sigma up to i (included)
    mus_S = [sum(mus[:i + 1]) for i in range(len(mus))]
    sigmas_S = [np.sqrt(sum(sigmas[j] ** 2 for j in range(0, i + 1))) for i in range(len(sigmas))]

    # Evaluating expected cost up to q=t_max (coverage: 99.9% for mu+3sigma)
    t_max = mus_S[-1] + 3*sigmas_S[-1]

    # sum of CDF up to i (excluded) with step size=precision
    sum_p_below_q = [0]
    sum_p_above_q = [0]

    for i in range(len(mus)):
        sum_below = 0
        t = 0
        while t <= q:
            # avoiding call to CDF for demand strictly before company 0
            # this trick is necessary to rescale the sum of CDF for i=0 with the number of steps taken
            if i==0:
                sum_p_below_q[0] += 1

            sum_below += norm.cdf(t, mus_S[i], sigmas_S[i])
            t += precision

        sum_above = 0
        t = q
        while t <= t_max:
            if i==0:
                sum_p_above_q[0] += 1

            sum_above += norm.cdf(t, mus_S[i], sigmas_S[i])
            t += precision

        sum_p_below_q.append(sum_below)
        sum_p_above_q.append(sum_above)

    # need to multiply the sums of CDF values by step width (precision) to get integral (area) of CDF
    cost = q * c_train
    for i in range(len(mus)):
        cost += c_ph[i] * precision * (sum_p_below_q[i] - sum_p_below_q[i+1]) + c_truck[i] * precision * (sum_p_above_q[i] - sum_p_above_q[i+1])

    return cost

def expected_n_trucks(q, mus, sigmas):
    """
    Computes the expected number of trucks, using the normal loss function
    Equivalent to expected lost sales
    L(z) = E[(Z-z)+] = f(z)-z(1-F(z))
    L(q) = sigma*L((q-mu)/sigma)
    """
    mu = sum(mus)
    sigma = np.sqrt(sum(sigmas[i] ** 2 for i in range(len(sigmas))))
    z = (q - mu) / sigma
    loss = norm.pdf(z) - z * (1 - norm.cdf(z))
    return sigma * loss

def expected_modal_split(q, mus, sigmas):
    """
    Computes the expected modal split
    Equivalent to expected fill rate
    EMS = (E[total] - E[trucks]) / E[total]
    """
    return (sum(mus) - expected_n_trucks(q, mus, sigmas)) / sum(mus)

