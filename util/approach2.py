import math
import random
from copy import deepcopy
import itertools
import util.clustering as clustering
import numpy as np
import util.markov_routine_detector as markov_routine_detector
import pickle

calculate_diversity = False
CSV_INPUT_FILE_NAME = ''
SOLUTION_BACKUP_FILE = ''
#
# activity_labels, activities_per_day = markov_routine_detector.read_training_data(CSV_INPUT_FILE_NAME)
# activity_label_index_dict = {k: v for v, k in enumerate(activity_labels)}
# markov_model, activity_count = markov_routine_detector.compute_markov_model(len(activity_labels),
#                                                                             activities_per_day,
#                                                                             activity_label_index_dict)
# start_likelihood, end_likelihood = markov_routine_detector.find_start_and_end_activities(len(activity_labels),
#                                                                                          activities_per_day,
#                                                                                          activity_label_index_dict)
# len_prob = markov_routine_detector.get_length_probability(activities_per_day)
# for i in range(len(activities_per_day)):
#     activities_per_day[i] = [k[0] for k in activities_per_day[i]]
global activity_labels, activities_per_day, activity_label_index_dict, markov_model, activity_count, start_likelihood, \
    end_likelihood, len_prob


def set_global_metrics(activity_labels_local, activities_per_day_local, activity_label_index_dict_local,
                       markov_model_local, activity_count_local, start_likelihood_local, end_likelihood_local):
    global activity_labels, activities_per_day, activity_label_index_dict, markov_model, activity_count, \
        start_likelihood, end_likelihood, len_prob
    activity_labels = activity_labels_local
    activities_per_day = activities_per_day_local
    activity_label_index_dict = activity_label_index_dict_local
    markov_model = markov_model_local
    activity_count = activity_count_local
    start_likelihood = start_likelihood_local
    end_likelihood = end_likelihood_local
    len_prob = markov_routine_detector.get_length_probability(activities_per_day)
    for i in range(len(activities_per_day)):
        activities_per_day[i] = [k[0] for k in activities_per_day[i]]


def calculate_entropies(markov_model_local, activity_count_local, activity_per_day_local,
                        activity_label_index_dict_local):
    population_local = []
    for i in range(len(activity_per_day_local)):
        population_local.append((activity_per_day_local[i],
                                 markov_routine_detector.compute_entropy(markov_model_local, activity_count_local,
                                                                         activity_per_day_local[i],
                                                                         activity_label_index_dict_local)))
    return population_local


def single_point_crossover(p1, p2):
    new_generation_local = []
    if len(p1) > len(p2):
        n = random.randint(1, len(p1) - 1)
    else:
        n = random.randint(1, len(p2) - 1)

    new_generation_local.append(p1[0:n] + p2[n:])
    new_generation_local.append(p2[0:n] + p1[n:])
    return new_generation_local


def double_point_crossover(p1, p2):
    new_generation_local = []
    if len(p1) > len(p2):
        n1 = random.randint(1, len(p1) - 2)
        n2 = random.randint(n1 + 1, len(p1) - 1)
    else:
        n1 = random.randint(1, len(p2) - 2)
        n2 = random.randint(n1 + 1, len(p2) - 1)

    new_generation_local.append(p1[0:n1] + p2[n1:n2] + p1[n2:])
    new_generation_local.append(p2[0:n1] + p1[n1:n2] + p2[n2:])
    return new_generation_local


def second_parent_order_based_crossover(p1, p2):
    n = random.randint(1, len(p1) - 1)
    offspring = p1[0:n]
    remainder_of_p1 = p1[n:]
    for i in range(len(p2)):
        if p2[i] in remainder_of_p1:
            offspring.append(p2[i])
            remainder_of_p1.remove(p2[i])

    return [offspring]


def weighted_random(pairs):
    total = sum(pair[1] for pair in pairs)
    if total == 0:
        return pairs[random.randint(0, len(pairs) - 1)][0]
    r = random.randint(0, math.floor(total))  # - 1) # 1 and -1
    for (value, weight) in pairs:
        r -= weight
        if r <= 0: return value


def pick_operator(operators):
    total = sum(op.probability * 100 for op in operators)
    r = random.randint(1, math.floor(total) - 1)
    for op in operators:
        r -= op.probability * 100
        if r <= 0: return op.population


def calculate_fitness(activity_lists):
    result = []
    for individual in range(len(activity_lists)):
        if len(activity_lists[individual]) in len_prob.keys():
            fitness = 0.6 * len_prob[len(activity_lists[individual])] + 0.4 * end_likelihood[
                activity_label_index_dict[activity_lists[individual][len(activity_lists[individual]) - 1]]]
        else:
            # we wont accept any sequences that have a length that was not seen before
            result.append((activity_lists[individual], 0))
            continue
        fitness *= start_likelihood[activity_label_index_dict[activity_lists[individual][0]]]
        transitions = 0
        for j in range(len(activity_lists[individual])):
            if j == 0:
                continue
            fitness *= markov_model[activity_label_index_dict[activity_lists[individual][j - 1]]][
                activity_label_index_dict[activity_lists[individual][j]]]
            transitions += 1
        fitness = pow(fitness, 1 / (transitions + 2)) * 1000
        result.append((activity_lists[individual], fitness))

    return result


def calculate_single_fitness(sequence):
    if len(sequence) in len_prob.keys():
        fitness = 0.6 * len_prob[len(sequence)] + 0.4 * end_likelihood[
            activity_label_index_dict[sequence[len(sequence) - 1]]]
    else:
        return 0
    fitness *= start_likelihood[activity_label_index_dict[sequence[0]]]
    transitions = 0
    for j in range(len(sequence)):
        if j == 0:
            continue
        fitness *= markov_model[activity_label_index_dict[sequence[j - 1]]][
            activity_label_index_dict[sequence[j]]]
        transitions += 1
    fitness = pow(fitness, 1 / (transitions + 2)) * 1000
    return fitness


def swapping_mutation(p):
    q = p.copy()
    n = random.randint(0, len(p) - 2)
    m = random.randint(n + 1, len(p) - 1)
    aux = q[n]
    q[n] = q[m]
    q[m] = aux
    return q


def altering_mutation(p):
    set_of_genes = activity_labels
    q = p.copy()
    n = random.randint(0, len(q) - 1)
    m = random.randint(0, len(set_of_genes) - 1)
    q[n] = set_of_genes[m]
    return q


def mutate_entire_generation(generation):
    for i in range(len(generation)):
        n = random.randint(0, len(generation[i]) - 1)
        m = random.randint(0, len(generation[i]) - 1)
        if n == m:
            continue
        aux = generation[i][n]
        generation[i][n] = generation[i][m]
        generation[i][m] = aux

    return generation


def dominance(X, Y):
    # pareto dominance between two sequences
    # X dominates Y in every aspect
    if len(X) not in len_prob.keys():
        return False
    if len(Y) in len_prob.keys():
        if len_prob[len(X)] < len_prob[len(Y)]:
            return False
    if start_likelihood[activity_label_index_dict[X[0]]] < start_likelihood[activity_label_index_dict[Y[0]]]:
        return False
    if end_likelihood[activity_label_index_dict[X[len(X) - 1]]] < end_likelihood[
        activity_label_index_dict[Y[len(Y) - 1]]]:
        return False

    for i in range(min(len(X), len(Y))):
        if i == 0:
            continue
        if markov_model[activity_label_index_dict[X[i - 1]]][activity_label_index_dict[X[i]]] < \
                markov_model[activity_label_index_dict[Y[i - 1]]][activity_label_index_dict[Y[i]]]:
            return False

    return True


class Operator:
    def __init__(self):
        self.function = None
        self.population = []
        self.progress = 0
        self.probability = 0

    def __init__(self, func):
        self.population = []
        self.progress = 0
        self.function = func
        self.probability = 0

    def add_to_population_mutate(self, p1):
        if not callable(self.function):
            print("ERROR: Operator class has incorrect function set (not callable)")
            return
        res = self.function(p1)
        self.population.append(res)
        return res

    def add_to_population_crossover(self, p1, p2):
        if not callable(self.function):
            print("ERROR: Operator class has incorrect function set (not callable)")
            return
        res = self.function(p1, p2)
        if isinstance(res[0], list):
            self.population.extend(res)
        else:
            self.population.append(res)

        return res


K1 = 0.3
K2 = 0.3
K3 = 0.2
MIN_SELECTION_PROB = 0.0

all_solutions = []
find_best = False

crossover_probability = [(True, 65), (False, 35)]
mutation_probability = [(True, 20), (False, 80)]


def dynamic_application_of_operators():
    return dynamic_application_of_operators_p(20, len(activities_per_day))


def dynamic_application_of_operators_p(number_of_generation, size_of_popupation):
    new_generation = deepcopy(activities_per_day)

    diversity = 0
    for t in range(number_of_generation):
        crossovers = [Operator(single_point_crossover), Operator(double_point_crossover),
                      Operator(second_parent_order_based_crossover)]
        mutations = [Operator(swapping_mutation), Operator(altering_mutation)]
        population = calculate_fitness(new_generation)
        for _ in range(size_of_popupation):
            p1 = weighted_random(population)
            p2 = weighted_random(population)
            if p1 is None or p2 is None:
                raise NameError("Weighted random")
                continue  # ERROR
            for operator in crossovers:
                if not weighted_random(crossover_probability):
                    operator.population.append(p1)
                    operator.population.append(p2)
                    operator.progress += 0.5
                    continue
                descendents = operator.add_to_population_crossover(p1, p2)
                # quick fix to balance number of offsprings cause of third type of crossover
                if len(descendents) == 1:
                    descendents.extend(operator.add_to_population_crossover(p2, p1))
                for D in descendents:
                    if calculate_single_fitness(D) == 0:
                        operator.progress += 0  # symbolic
                        continue
                    ddp1 = dominance(D, p1)
                    ddp2 = dominance(D, p2)
                    dp1d = dominance(p1, D)
                    dp2d = dominance(p2, D)
                    if ddp1 and ddp2:
                        operator.progress += 1
                    else:
                        if ddp1 or ddp2:
                            operator.progress += max(1 - ((K1 * t) / number_of_generation), 0.5)
                        else:
                            if dp1d or dp2d:
                                operator.progress += max(0.5 - ((K2 * t) / number_of_generation), 0)
                            else:
                                operator.progress += 0.5

        for operator in crossovers:
            if find_best:
                for l in operator.population:
                    if calculate_single_fitness(l) != 0:
                        if l not in all_solutions:
                            all_solutions.append(l)
            operator.fit = calculate_fitness(operator.population)
            operator.progress /= len(operator.population)
            # operator.progress *= 10
        if sum(op.progress for op in crossovers) < 0.1:
            # print("Reinitialization \n")
            new_generation = []
            for operator in crossovers:
                for element in operator.population:
                    if calculate_single_fitness(element) != 0:
                        new_generation.append(element)
        else:
            for operator in crossovers:
                operator.probability = (operator.progress / sum(op.progress for op in crossovers)) * (
                        1 - len(crossovers) * MIN_SELECTION_PROB) + MIN_SELECTION_PROB

        new_generation = pick_operator(crossovers)
        if new_generation is None:
            raise Exception
            # continue #ERROR

        for i in range(len(new_generation)):
            for operator in mutations:
                if not weighted_random(crossover_probability):
                    operator.population.append(new_generation[i])
                    operator.progress += max(1 - ((K3 * t) / number_of_generation), 0.5)
                    continue
                D = operator.add_to_population_mutate(new_generation[i])
                if calculate_single_fitness(D) == 0:
                    operator.progress += 0  # symbolic
                    continue
                ddp = dominance(D, new_generation[i])
                dpd = dominance(new_generation[i], D)
                if ddp:
                    operator.progress += 1
                else:
                    if dpd:
                        operator.progress += 0
                    else:
                        operator.progress += max(1 - ((K3 * t) / number_of_generation), 0.5)

        for operator in mutations:
            if find_best:
                for l in operator.population:
                    if calculate_single_fitness(l) != 0:
                        if l not in all_solutions:
                            all_solutions.append(l)
            operator.fit = calculate_fitness(operator.population)
            operator.progress /= len(operator.population)
        if sum(op.progress for op in mutations) < 0.1:
            # print("Reinitialization \n")
            new_generation = []
            for operator in mutations:
                for element in operator.population:
                    if calculate_single_fitness(element) != 0:
                        new_generation.append(element)
        else:
            for operator in mutations:
                operator.probability = (operator.progress / sum(op.progress for op in mutations)) * (
                        1 - len(mutations) * MIN_SELECTION_PROB) + MIN_SELECTION_PROB
            new_generation = pick_operator(mutations)
        if calculate_diversity:
            diversity += len(set([tuple(s) for s in new_generation])) / len(new_generation)

    population = calculate_fitness(new_generation)
    population.sort(key=lambda tup: tup[1])
    population.reverse()
    if calculate_diversity:
        diversity /= number_of_generation
    return population, diversity


def first_approach():
    return first_approach_p(50, 60)


def first_approach_p(number_of_generations, size_of_population):
    new_generation = deepcopy(activities_per_day)
    diversity = 0
    elites = round(size_of_population * 0.2)
    rest = round((size_of_population - elites) / 2)
    for i in range(number_of_generations):
        if find_best:
            for l in new_generation:
                if calculate_single_fitness(l) != 0:
                    if l not in all_solutions:
                        all_solutions.append(l)
        population = calculate_fitness(new_generation)
        population.sort(key=lambda tup: tup[1])
        population.reverse()
        new_generation = []
        if elites > len(population):
            for j in range(len(population)):
                new_generation.append(population[j][0])
        else:
            for j in range(elites):
                new_generation.append(population[j][0])
        for j in range(rest):
            n = weighted_random(population)
            m = weighted_random(population)
            children = single_point_crossover(n, m)
            new_generation.append(children[0])
            new_generation.append(children[1])
        mutate_entire_generation(new_generation)
        if calculate_diversity:
            diversity += len(set([tuple(s) for s in new_generation])) / len(new_generation)

    population = calculate_fitness(new_generation)
    population.sort(key=lambda tup: tup[1])
    population.reverse()
    if calculate_diversity:
        diversity /= number_of_generations
    return population, diversity


def find_best_soltions():
    number_of_best_values = math.ceil(math.log2(len(activities_per_day)))
    sol = []
    for length in len_prob.keys():
        sol.extend(list(x) for x in itertools.product(activity_labels, repeat=length))
    sol = calculate_fitness(sol)
    sol.sort(key=lambda tup: tup[1])
    sol.reverse()
    return sol[0:number_of_best_values]


def generate_population(length, length_w, start_w, markov_w):
    population = []
    control_p = 0.7
    while len(population) < length:
        if random.randint(1, 10) / 10 <= control_p:
            l = weighted_random(length_w)
        else:
            l = random.randint(min([k for k, v in len_prob.items()]), max([k for k, v in len_prob.items()]))
        if random.randint(1, 10) / 10 <= control_p:
            a = weighted_random(start_w)
        else:
            a = activity_labels[random.randint(0, len(activity_labels) - 1)]
        individual = [a]
        while len(individual) < l - 1:
            if random.randint(1, 10) / 10 <= control_p:
                a = weighted_random(markov_w[a])
            else:
                a = activity_labels[random.randint(0, len(activity_labels) - 1)]
            individual.append(a)
        if random.randint(1, 10) / 10 <= control_p:
            a = weighted_random(markov_w[a])
            stop = 0
            while end_likelihood[activity_label_index_dict[a]] == 0 or stop == 10:
                a = weighted_random(markov_w[a])
                stop += 1
        else:
            a = activity_labels[random.randint(0, len(activity_labels) - 1)]
        individual.append(a)
        population.append(individual)
        del individual
    return population


def elitism_with_clustering():
    return elitism_with_clustering_p(30, 30)


def elitism_with_clustering_p(nr_of_generations, size_of_population):
    activities_w_equal_weights = [(a, 10) for a in activity_labels]
    length_weigths = [(k, round(v * 100)) for k, v in len_prob.items()]
    start_weigths = []
    end_weigths = []
    markov_weigths = {}
    for a in activity_labels:
        start_weigths.append((a, round(start_likelihood[activity_label_index_dict[a]] * 100)))
        end_weigths.append((a, round(end_likelihood[activity_label_index_dict[a]] * 100)))
        weigths_list = []
        for m in range(len(markov_model[activity_label_index_dict[a]])):
            weigths_list.append((activity_labels[m], round(markov_model[activity_label_index_dict[a]][m] * 100)))
        markov_weigths[a] = weigths_list
        del weigths_list

    # ==================================================================================================================
    # generate initial population
    population = generate_population(size_of_population, length_weigths, start_weigths, markov_weigths)

    # ==================================================================================================================
    # start evolution
    diversity = 0
    new_generation = []
    for gen in range(nr_of_generations):
        if find_best:
            for l in population:
                if calculate_single_fitness(l) != 0:
                    if l not in all_solutions:
                        all_solutions.append(l)
        cluster = clustering.cluster(population)
        population_with_fitness = calculate_fitness(population)
        for center in cluster.cluster_centers:
            c = [population_with_fitness[center]] + [population_with_fitness[ind] for ind, x in
                                                     enumerate(cluster.cluster_membership) if x == center]
            len_of_cluster = len(c)
            # we can apply different techniques for selecting the 2 best
            c.sort(key=lambda tup: tup[1])
            c.reverse()
            p1 = c[0][0]
            p2 = c[math.floor(len(c) / 2)][0]
            c = [p1, p2]
            c.extend(single_point_crossover(p1, p2))
            c.extend(single_point_crossover(p2, p1))
            c.extend(second_parent_order_based_crossover(p1, p2))
            c.extend(second_parent_order_based_crossover(p2, p1))
            c = calculate_fitness(c)
            c.sort(key=lambda tup: tup[1])
            c.reverse()
            if calculate_single_fitness(c[0][0]) == 0:
                c = generate_population(len_of_cluster, length_weigths, start_weigths, markov_weigths)
            else:
                c = [c[0][0]]
                while len(c) < len_of_cluster:
                    p = random.randint(0, len(c[0]) - 1)
                    if random.randint(1, 10) / 10 <= 0.5 or p == 0:
                        a = weighted_random(markov_weigths[c[0][p - 1]])
                    else:
                        a = activity_labels[random.randint(0, len(activity_labels) - 1)]
                    mut = deepcopy(c[0])
                    mut[p] = a
                    c.append(mut)
            new_generation.extend(c)
        if calculate_diversity:
            diversity += len(set([tuple(s) for s in new_generation])) / len(new_generation)
        population = deepcopy(new_generation)
        new_generation = []
    final = calculate_fitness(population)
    final.sort(key=lambda tup: tup[1])
    final.reverse()
    if calculate_diversity:
        diversity /= nr_of_generations
    return final, diversity


def recalculate_input(input_dataset):
    global activity_labels, activities_per_day, activity_label_index_dict, markov_model, activity_count, start_likelihood, end_likelihood, len_prob
    activity_labels, activities_per_day = markov_routine_detector.read_training_data(input_dataset)
    activity_label_index_dict = {k: v for v, k in enumerate(activity_labels)}
    markov_model, activity_count = markov_routine_detector.compute_markov_model(len(activity_labels),
                                                                                activities_per_day,
                                                                                activity_label_index_dict)
    start_likelihood, end_likelihood = markov_routine_detector.find_start_and_end_activities(len(activity_labels),
                                                                                             activities_per_day,
                                                                                             activity_label_index_dict)
    len_prob = markov_routine_detector.get_length_probability(activities_per_day)
    for i in range(len(activities_per_day)):
        activities_per_day[i] = [k[0] for k in activities_per_day[i]]


def build_solution_file(output):
    global find_best
    find_best = True
    algorithms = [first_approach_p, dynamic_application_of_operators_p,
                  elitism_with_clustering_p]
    for size_of_pop in [50]:
        for nr_of_gen in [50]:
            for nr_of_runs in [20]:
                for n in range(nr_of_runs):
                    for a in range(len(algorithms)):
                        try:
                            algorithms[a](nr_of_gen, size_of_pop)
                        except:
                            print("Error")

    open_file = open(output, "wb")
    pickle.dump(all_solutions, open_file)
    open_file.close()


if __name__ == '__main__':
    dynamic_application_of_operators()
