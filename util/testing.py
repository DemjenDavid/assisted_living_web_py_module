import csv
import math
import multiprocessing
import pickle
import time
import tabulate
import util.approach2 as approach2


def executor(parameter):
    (function, nr_of_gen, size_of_gen, test_dataset, i) = parameter
    errors = 0
    best_solution = None
    ex_time = -1
    diversity = 0
    try:
        start_time = time.time()
        approach2.recalculate_input(test_dataset)
        approach2.find_best = False
        sol_all, diversity = function(nr_of_gen, size_of_gen)
        ex_time = time.time() - start_time
        best_solution = sol_all[0]
    except:
        errors = 1
    return (best_solution, ex_time, errors, diversity)


def test_with_multiple_runs_parallel(input_dataset, solution_backup_file, output_file):
    open_file = open(solution_backup_file, "rb")
    all_solutions = pickle.load(open_file)
    open_file.close()
    with open(output_file, mode='w', newline='', encoding='utf-8') as output_file:
        csv_writer = csv.writer(output_file, delimiter=',', quoting=csv.QUOTE_NONE)
        solutions = approach2.calculate_fitness(all_solutions)
        solutions.sort(key=lambda tup: tup[1])
        solutions.reverse()
        csv_writer.writerow(['Nr of known solutions', len(all_solutions)])
        nr_of_accepted_solutions = math.ceil(math.sqrt(len(solutions)))
        solutions = solutions[0:nr_of_accepted_solutions + 1]
        csv_writer.writerow(['Nr of accepted solutions', nr_of_accepted_solutions])
        del all_solutions
        print(solutions)
        algorithms = [approach2.first_approach_p, approach2.dynamic_application_of_operators_p,
                      approach2.elitism_with_clustering_p]
        al_names = ["Simple GA", "Dynamic Operators GA", "Elitism with Clustering GA"]
        headers = ["Algorithm", "L. Accuracy", "S. Accuracy", "Avg Fit", "Avg Diversity", "Errors", "Avg Ex Time",
                   "Results"]
        workers = multiprocessing.Pool(3)
        for size_of_pop in [40]:
            for nr_of_gen in [30]:
                print("Nr of generations = ", nr_of_gen)
                print("Size of population = ", size_of_pop)
                csv_writer.writerow(["Nr of generations = ", nr_of_gen])
                csv_writer.writerow(["Size of population = ", size_of_pop])
                for nr_of_runs in [10]:
                    csv_writer.writerow(["Nr of runs = ", nr_of_runs])
                    loose_accuracy = [0] * len(algorithms)
                    top_results = [[0] * (nr_of_accepted_solutions + 1) for k in range(len(algorithms))]
                    errors = [0] * len(algorithms)
                    avg_fitness = [0] * len(algorithms)
                    avg_diversity = [0] * len(algorithms)
                    ex_time = [0] * len(algorithms)
                    for a in range(len(algorithms)):
                        parameter = []
                        for i in range(nr_of_runs):
                            parameter.append((algorithms[a], nr_of_gen, size_of_pop, input_dataset, i))
                        thread_results = workers.map(executor, parameter)
                        for (result, et, err, div) in thread_results:
                            errors[a] += err
                            if err != 0:
                                continue
                            avg_diversity[a] += div
                            avg_fitness[a] += result[1]
                            ex_time[a] += et
                            if result in solutions:
                                loose_accuracy[a] += 1
                                for s in range(len(solutions)):
                                    if result == solutions[s]:
                                        top_results[a][s] = top_results[a][s] + 1
                                        break
                    result_data = []
                    for alg in range(len(algorithms)):
                        try:
                            result_data.append([al_names[alg], loose_accuracy[alg] / (nr_of_runs - errors[alg]),
                                                top_results[alg][0] / (nr_of_runs - errors[alg]),
                                                (avg_fitness[alg] / (nr_of_runs - errors[alg])) / solutions[0][1],
                                                avg_diversity[alg] / (nr_of_runs - errors[a]), errors[alg],
                                                ex_time[alg] / (nr_of_runs - errors[alg])])
                        except:
                            print("Error: Div by zero")
                    csv_writer.writerow(headers)
                    for r in result_data:
                        csv_writer.writerow(r)
                    print(tabulate.tabulate(result_data, headers=headers, tablefmt='orgtbl'))


def build_solution_file(output_file):
    approach2.find_best = True
    algorithms = [approach2.first_approach_p, approach2.dynamic_application_of_operators_p,
                  approach2.elitism_with_clustering_p]
    for size_of_pop in [50, 100]:
        for nr_of_gen in [50, 100]:
            for nr_of_runs in [10]:
                for _ in range(len(nr_of_runs)):
                    for a in range(len(algorithms)):
                        algorithms[a](nr_of_gen, size_of_pop)

    open_file = open(output_file, "wb")
    pickle.dump(approach2.all_solutions, open_file)
    open_file.close()


if __name__ == '__main__':
    test_with_multiple_runs_parallel("mock2.csv", "mock2_solutions.txt", "result_folder/results.csv")
