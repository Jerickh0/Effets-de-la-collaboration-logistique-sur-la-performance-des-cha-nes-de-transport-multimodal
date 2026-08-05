import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import poisson, norm

def set_colors():
    # reserving specific colors in pyplot
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    colors.pop(4)
    colors.pop(3)
    plt.gca().set_prop_cycle('color', colors)

def ps_uniform_discrete(max_demands):
    """
    Computes aggregate demands assuming UNIFORM DISTRIBUTIONS by convolution
    :param max_demands: vector of max demands
    :return: matrix p_s[i][t] probability that companies before i have aggregate demand t
    """
    p_s = [[1]]
    for i in range(1, len(max_demands)):
        dist_prec = [1 / (max_demands[i-1] + 1) for _ in range(max_demands[i-1] + 1)]
        p_s.append(np.convolve(p_s[i - 1], dist_prec))
    return p_s

def ps_poisson(lambdas):
    """
    Computes aggregate demands assuming POISSON DISTRIBUTIONS
    :param lambdas: vector of mean demands
    :return: matrix p_s[i][t] probability that companies before i have aggregate demand t
    """
    p_s = [[1]]
    lambda_S = lambdas[0]
    for i in range(1, len(lambdas)):
        dist_prec = []
        for t in range(lambda_S * 2):
            dist_prec.append(poisson.pmf(t, lambda_S))
        p_s.append(dist_prec)
        lambda_S += lambdas[i]
    return p_s

def px_poisson(lambdas):
    """
    Computes P(X_i >= t) for all company i and t in [0, 2*sum(lambdas)]
    :param lambdas: vector of mean demands
    :return: matrix p_x[i][t] probability that X_i >= t
    """
    t_max = sum(lambdas) * 2
    probability_matrix = [[0 for _ in range(t_max)] for _ in range(len(lambdas))]
    for i in range(len(lambdas)):
        p = 1
        for t in range(t_max):
            probability_matrix[i][t] = p
            p -= poisson.pmf(t, lambdas[i])
    return probability_matrix

def p_ai_uniform_discrete(max_demands):
    """
    Computes Pr(Ai(t)), the probability that t-th unit belong to company i
    :param max_demands: vector of max demands
    :return: matrix p[i][t]
    """
    p_s = ps_uniform_discrete(max_demands)
    s_max = sum(max_demands)
    probability_matrix =[]
    # Look at every company i
    for i in range(len(max_demands)):
        max_i = max_demands[i]
        probability_vector_i = []
        # Compute the probability that each t-th unit belongs to i
        for t in range(s_max + 1):
            proba_i_t = 0
            # Only consider aggregate demand of previous companies s that make Pr(A(i, t)) possible
            for s in range(max(0, t - max_i), min(t, len(p_s[i]))):
                # p_x = Pr(X_i >= t-s)
                p_x = (max_i - (t - s) + 1) / (max_i + 1)
                proba_i_t += p_s[i][s] * p_x
            probability_vector_i.append(proba_i_t)
        probability_matrix.append(probability_vector_i)
    return probability_matrix

def p_ai_poisson(lambdas):
    p_s = ps_poisson(lambdas)
    p_x = px_poisson(lambdas)
    t_max = sum(lambdas) * 2
    probability_matrix = [[0 for _ in range(t_max)] for _ in range(len(lambdas))]
    for i in range(len(lambdas)):
        for t in range(t_max):
            proba_i_t = 0
            for s in range(min(t, len(p_s[i]))):
                proba_i_t += p_s[i][s] * p_x[i][t-s]
            probability_matrix[i][t] = proba_i_t
    return probability_matrix

def p_ai_normal(mus, sigmas):
    t_max = sum(mus) * 2
    probability_matrix = [[0 for _ in range(t_max)] for _ in range(len(mus))]
    for t in range(t_max):
        probability_matrix[0][t] = 1 - norm.cdf(t, mus[0], sigmas[0])
        for i in range(1, len(mus)):
            mu1 = sum(mus[:i])
            mu2 = mu1 + mus[i]
            sigma1 = np.sqrt(sum(sigmas[i] ** 2 for i in range(0, i)))
            sigma2 = np.sqrt(sum(sigmas[i] ** 2 for i in range(0, i + 1)))
            probability_matrix[i][t] = (1 - norm.cdf(t, mu2, sigma2)) - (1 - norm.cdf(t, mu1, sigma1))
    return probability_matrix

def p_ai_normal(mus, sigmas):
    t_max = sum(mus) * 2
    mus_S = [sum(mus[:i + 1]) for i in range(len(mus))]
    sigmas_S = [np.sqrt(sum(sigmas[j] ** 2 for j in range(0, i + 1))) for i in range(len(sigmas))]
    probability_matrix = [[0 for _ in range(t_max)] for _ in range(len(mus))]
    for t in range(t_max):
        probability_matrix[0][t] = 1 - norm.cdf(t, mus[0], sigmas[0])
        for i in range(1, len(mus)):
            probability_matrix[i][t] = (1 - norm.cdf(t, mus_S[i], sigmas_S[i])) - (1 - norm.cdf(t, mus_S[i-1], sigmas_S[i-1]))
    return probability_matrix

def p_ai_poisson_independent(lambdas):
    # Arbitrary t after which we stop evaluating P(A_i(t))
    t_max = sum(lambdas) * 2
    probability_matrix = [[0 for _ in range(t_max)] for _ in range(len(lambdas))]
    # Look at every company i
    for i in range(len(lambdas)):
        l1 = sum(lambdas[:i])
        l2 = l1 + lambdas[i]
        # Compute the probability that each t-th unit belongs to i
        for t in range(1, t_max):
            p1 = poisson.cdf(t-1, l1)
            p2 = 1 - poisson.cdf(t-1, l2)
            probability_matrix[i][t] = p1 * p2
    return probability_matrix

def max_poisson_approx_error(lambdas):
    l1 = sum(lambdas[:-1])
    l2 = sum(lambdas)
    t = np.sqrt(l1*l2)
    p1 = poisson.cdf(t-1, l1)
    p2 = 1 - poisson.cdf(t-1, l2)
    return np.sqrt(p1*(1-p1)*p2*(1-p2))

def p_ai_normal_independent(mus, sigmas):
    probability_matrix = []
    t_max = sum(mus) * 2
    for i in range(len(mus)):
        probability_vector_i = [0]
        mu1 = sum(mus[:i])
        mu2 = mu1 + mus[i]
        temp = 0
        for j in range(i):
            temp += sigmas[j]**2
        sigma1 = np.sqrt(temp)
        sigma2 = np.sqrt(temp+sigmas[i]**2)
        for t in range(1, t_max + 1):
            if i == 0:
                p1 = 1
            else:
                p1 = norm.cdf(t-1, mu1, sigma1)
            p2 = 1 - norm.cdf(t-1, mu2, sigma2)
            probability_vector_i.append(p1 * p2)
        probability_matrix.append(probability_vector_i)
    return probability_matrix

def print_matrix(matrix):
    s = [[str(e) for e in row] for row in matrix]
    lens = [max(map(len, col)) for col in zip(*s)]
    fmt = '\t'.join('{{:{}}}'.format(x) for x in lens)
    table = [fmt.format(*row) for row in s]
    print('\n'.join(table))

def solve(p_ai, c_train, c_ph, c_truck):
    q = 0
    while q < len(p_ai[0]):
        s = 0
        for i in range(len(p_ai)):
            s += (c_ph[i] - c_truck[i]) * p_ai[i][q + 1]
        if c_train + s > 0:
            return q
        q += 1
    return None

def expected_cost_discrete(q, mus, sigmas, c_train, c_ph, c_truck):
    p_ai = p_ai_normal(mus, sigmas)
    cost = q * c_train
    for i in range(0, len(mus)):
        # p_ai[0]=0.9999... for slot t=0 to be ignored
        p1 = sum(p_ai[i][1:q+1])
        p2 = sum(p_ai[i][q+1:])
        cost += p1 * c_ph[i] + p2 * c_truck[i]
    return cost

def solve_normal_rounded(mus, sigmas, c_train, c_ph, c_truck):
    """
    Computes DISCRETE optimal train capacity using binary search
    """
    # Aggregated mu and sigma up to i (included)
    mus_S = [sum(mus[:i+1]) for i in range(len(mus))]
    sigmas_S = [np.sqrt(sum(sigmas[j]**2 for j in range(0, i+1))) for i in range(len(sigmas))]

    # Looking for marginal cost closest to 0
    highest_neg = 1
    lowest_pos = mus_S[-1]*2

    if marginal_cost_normal(highest_neg, mus_S, sigmas_S, c_train, c_ph, c_truck) > 0:
        raise Exception('Solver error on lower bound')
    if marginal_cost_normal(lowest_pos, mus_S, sigmas_S, c_train, c_ph, c_truck) < 0:
        raise Exception('Solver error on upper bound')

    while lowest_pos - highest_neg > 1:
        current = (highest_neg + lowest_pos) // 2
        current_cost = marginal_cost_normal(current, mus_S, sigmas_S, c_train, c_ph, c_truck)
        if current_cost < 0:
            highest_neg = current
        else:
            lowest_pos = current

    return lowest_pos

def p_ai_normal(mus, sigmas):
    """
    Computes entire probability matrix (up to arbitrary upper bound sum(mus)*2)
    """
    t_max = sum(mus) * 10
    mus_S = [sum(mus[:i + 1]) for i in range(len(mus))]
    sigmas_S = [np.sqrt(sum(sigmas[j] ** 2 for j in range(0, i + 1))) for i in range(len(sigmas))]
    probability_matrix = [[0 for _ in range(t_max)] for _ in range(len(mus))]
    for t in range(t_max):
        probability_matrix[0][t] = 1 - norm.cdf(t, mus[0], sigmas[0])
        for i in range(1, len(mus)):
            probability_matrix[i][t] = (1 - norm.cdf(t, mus_S[i], sigmas_S[i])) - (1 - norm.cdf(t, mus_S[i-1], sigmas_S[i-1]))
    return probability_matrix

def plot_pai_weighted(param, distri, c_train, c_ph, c_truck, approx_independence=False):

    if len(param) != len(c_ph) or len(param) != len(c_truck):
        raise Exception('Bad parameter cardinality')

    cost_factors = [c_ph[i]-c_truck[i] for i in range(len(c_ph))]

    if distri == 'uniform':
        pai = p_ai_uniform_discrete(param)
        graph_title = 'Uniform dist. \n max demands: {} | cost factors: {}'.format(param, cost_factors)
    elif distri == 'poisson':
        if approx_independence:
            pai = p_ai_poisson_independent(param)
            graph_title = 'Poisson dist. WITH INDEPENDENCE APPROX. \n lambdas: {} | cost factors: {}'.format(param, cost_factors)
        else:
            pai = p_ai_poisson(param)
            graph_title = 'Poisson dist. \n lambdas: {} | cost factors: {}'.format(param, cost_factors)
    else:
        raise Exception('Parameter must be either "uniform" or "poisson"')

    pai_c = [[pai[i][j]*cost_factors[i] for j in range(len(pai[i]))] for i in range(len(pai))]
    pai_s = [sum(pai_c[i][j] for i in range(len(pai))) for j in range(len(pai[0]))]

    q = solve(pai, c_train, c_ph, c_truck)

    set_colors()
    for i in range(len(pai_c)):
        plt.plot(range(1, len(pai_c[0])), pai_c[i][1:], label='Company {}'.format(i+1))
    plt.plot(range(1, len(pai_c[0])), pai_s[1:], label='Aggregated', color='tab:red')
    plt.xlabel('t')
    plt.ylabel('P(Ai(t))*(C_PH[i]-C_truck[i])')
    plt.axvline(1, color='black')
    plt.axhline(-c_train, label='-C_train', color='m', linestyle=':')
    plt.axvline(q, label='Q* = {}'.format(q), color='m', linestyle='--')
    plt.legend(loc='lower right')
    plt.title(graph_title)
    #plt.savefig('{}\lambdas {} - cost factors {}.pdf'.format(folder_path, param, cost_factors))
    plt.show()

#Ici, param est utilisé parce qu'on a 2 distrib différentes, il reprend donc max_demands ou lambdas selon le cas
def plot_pai(param, distri, approx_independence=False):
    if distri == 'uniform':
            pai = p_ai_uniform_discrete(param)
            graph_title = 'Uniform dist. | max demands: {}'.format(param)
    elif distri == 'poisson':
        if approx_independence:
            pai_approx = p_ai_poisson2(param)
        pai = p_ai_poisson(param)
        graph_title = 'Poisson dist. | lambdas: {}'.format(param)
    else:
        raise Exception('Parameter must be either "uniform" or "poisson"')

    pai_s = [sum(pai[i][j] for i in range(len(pai))) for j in range(len(pai[0]))]

    set_colors()
    for i in range(len(pai)):
        plt.plot(range(1, len(pai[0])), pai[i][1:], label='Company {}'.format(i+1))
    plt.plot(range(1, len(pai[0])), pai_s[1:], label='Aggregated', color='tab:red')

    if approx_independence and distri == 'poisson':
        for i in range(len(pai)):
            plt.plot(range(1, len(pai[0])), pai_approx[i][1:], color='k', linestyle=':')
        pai_s_approx = [sum(pai_approx[i][j] for i in range(len(pai_approx))) for j in range(len(pai_approx[0]))]
        plt.plot(range(1, len(pai[0])), pai_s_approx[1:], label='Approximated', color='k', linestyle=':')

    """
    #optional, use to plot approximation error
    p1 = [poisson.cdf(t-1, sum(param[:-1])) for t in range(len(pai[-1]))]
    p2 = [1-poisson.cdf(t-1, sum(param)) for t in range(len(pai[-1]))]
    p1_inv = [1-p1[t] for t in range(len(p1))]
    p2_inv = [1 - p2[t] for t in range(len(p2))]
    p = [np.sqrt(p1[t] * (1 - p1[t]) * p2[t] * (1 - p2[t])) for t in range(len(p1))]
    bound = [p[t]+pai[-1][t] for t in range(len(p))]

    plt.plot(range(1, len(pai[0])), pai[-1][1:], label='Last company', color='tab:green')
    plt.plot(range(1, len(pai[0])), pai_approx[-1][1:], color='k', linestyle=':', label='Approximated')

    plt.plot(range(1, len(pai[0])), p1[1:], label='P(X1+X2 < t)', linestyle='--', color='tab:orange')
    plt.plot(range(1, len(pai[0])), p2[1:], label='P(X1+X2+X3 >= t)', linestyle='-.', color='tab:olive')
    plt.plot(range(1, len(pai[0])), p1_inv[1:], label='1-P(X1+X2 < t)', linestyle='--', color='tab:purple')
    plt.plot(range(1, len(pai[0])), p2_inv[1:], label='1-P(X1+X2+X3 >= t)', linestyle='-.', color='tab:pink')
    plt.plot(range(1, len(pai[0])), bound[1:], label='Bound on error', linestyle='--', color='tab:red')

    plt.axvline(np.sqrt(sum(param[:-1])*sum(param)), label='Estimated max error')
    """

    """
    # optional, used to plot aggregated cumulative and aggregated mass
    cumu_S = [0]
    mass_S = [0]
    lambda_S = sum(param)
    for i in range(1, len(pai[0])):
        cumu_S.append(1 - poisson.cdf(i-1, lambda_S))
        mass_S.append(poisson.pmf(i, lambda_S))
    plt.plot(range(1, len(pai[0])), cumu_S[1:], label='1-cumulated')
    plt.plot(range(1, len(pai[0])), mass_S[1:], label='Cumulated mass')
    """

    plt.xlabel('t')
    plt.ylabel('P(Ai(t))')
    plt.legend(loc='upper right')
    plt.axvline(1, color='black')
    index_m = pai[-1].index(max(pai[-1]))
    #print(index_m)
    #plt.axvline(index_m)
    plt.title(graph_title)
    plt.show()

def sim_pai_poisson(n_scenarios, lambdas):
    x = []
    for i in range(n_scenarios):
        x_i = []
        for l in lambdas:
            x_i.append(poisson.rvs(l))
        x.append(x_i)

    t_max = sum(lambdas) * 2
    probability_matrix = [[0 for _ in range(t_max)] for _ in range(len(lambdas))]

    for t in range(t_max):
        for s in x:
            for i in range(len(lambdas)):
                if sum(s[:i+1]) >= t:
                    probability_matrix[i][t] += 1
                    break

    for i in range(len(lambdas)):
        for t in range(t_max):
            probability_matrix[i][t] /= n_scenarios

    return probability_matrix

def test_p_ratio(l1, l2):
    t_max = (l1+l2)*2
    pmf1 = [poisson.pmf(t, l1) for t in range(t_max)]
    pmf2 = [poisson.pmf(t, l1+l2) for t in range(t_max)]
    pmf_double = [2*pmf1[t] for t in range(t_max)]
    s1 = [poisson.cdf(t, l1) for t in range(t_max)]
    s2 = [poisson.cdf(t, l1+l2) for t in range(t_max)]
    ratio = [(s2[t]-s1[t])/s1[t] for t in range(t_max)]
    print(s1)
    print(s2)
    print(ratio)

    plt.plot(pmf1, label='P(X1=t)')
    #plt.plot(pmf_double, label='2*P(X1=t)')
    plt.plot(pmf2, label='P(X1+X2=t)')
    #plt.plot(s1, label='P(X1 <= t)')
    #plt.plot(s2, label='P(X1+X2 <= t)')
    #plt.plot(ratio, label='ratio')
    plt.legend(loc='upper left')
    plt.show()