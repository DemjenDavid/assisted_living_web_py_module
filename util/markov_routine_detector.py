import csv
import datetime
import math

import numpy as np

CSV_INPUT_FILE_NAME = 'p1_activities.csv'
SPLIT_FACTOR = 0.8
DURATION_CONFIDENCE = 0.9
SECONDS_PER_HOUR = 3600
END_PROBABILITY_WEIGHT = 0.6
LENGTH_PROBABILITY_WEIGHT = 0.4


def read_training_data(file_name):
    with open(file_name) as training_data_file:
        activity_labels_local = []
        activities_per_day_local = []
        current_day_activities = []
        current_day = 0

        csv_reader = csv.DictReader(training_data_file)

        for row in csv_reader:
            if row['Activity name'] not in activity_labels_local:
                activity_labels_local.append(row['Activity name'])

            dateS = datetime.datetime.strptime(row['Start time'], '%Y-%m-%d %H:%M:%S')  # first timestamp
            dateE = datetime.datetime.strptime(row['End time'], '%Y-%m-%d %H:%M:%S')  # second timestamp
            activity_label_duration_tuple = (row['Activity name'], dateE - dateS)

            if current_day == 0:  # assign current day for first pass
                current_day = dateS.day

            if current_day == dateS.day:  # add activity tuple to current day list of activities
                current_day_activities.append(activity_label_duration_tuple)
            else:  # update activity matrix and current day
                current_day = dateS.day
                activities_per_day_local.append(current_day_activities)
                current_day_activities = [activity_label_duration_tuple]

        activities_per_day_local.append(current_day_activities)  # append last day to activity matrix

        return activity_labels_local, activities_per_day_local


def compute_markov_model(nr_activities_distinct, activities_per_day_local, activity_label_index_dict_local):
    markov_model_local = np.zeros((nr_activities_distinct, nr_activities_distinct))
    activity_count_local = np.zeros(nr_activities_distinct, int)  # frequency array to count activities

    for i in range(len(activities_per_day_local)):
        for j in range(len(activities_per_day_local[i])):
            # if j != len(activities_per_day_local[i]) - 1: #in case we dont count activies that are ending the dayit
            activity_count_local[activity_label_index_dict_local[activities_per_day_local[i][j][0]]] += 1

            if j > 0:
                markov_model_local[activity_label_index_dict_local[activities_per_day_local[i][j - 1][0]],
                                   activity_label_index_dict_local[activities_per_day_local[i][j][0]]] += 1

    for i in range(nr_activities_distinct):
        markov_model_local[i] /= activity_count_local[i]  # compute probability by dividing favorable / total cases

    return markov_model_local, activity_count_local


def compute_entropy(markov_model_local, activity_count_local, activity_sequence, activity_label_index_dict_local):
    total_activities = np.sum(activity_count_local)
    entropy_local = 0.

    for i in range(len(activity_sequence) - 1):
        start_activity_index = activity_label_index_dict_local[activity_sequence[i][0]]
        end_activity_index = activity_label_index_dict_local[activity_sequence[i + 1][0]]

        if markov_model_local[start_activity_index][end_activity_index] != 0:
            entropy_local += markov_model_local[start_activity_index][end_activity_index] \
                             * math.log(markov_model_local[start_activity_index][end_activity_index]) \
                             * (activity_count_local[start_activity_index] / total_activities)

    return -entropy_local


# TODO What is this function used for?
def markov_chain_product(markov_model_local, activity_sequence, activity_label_index_dict_local, start_likelihood_local,
                         end_likelihood_local, len_prob_local):
    product = start_likelihood_local[activity_label_index_dict_local[activity_sequence[0][0]]]
    for i in range(len(activity_sequence) - 1):
        start_activity_index = activity_label_index_dict_local[activity_sequence[i][0]]
        end_activity_index = activity_label_index_dict_local[activity_sequence[i + 1][0]]

        if markov_model_local[start_activity_index][end_activity_index] != 0:
            product *= markov_model_local[start_activity_index][end_activity_index]

    product *= (end_likelihood_local[activity_label_index_dict_local[activity_sequence[len(activity_sequence) - 1][0]]]
                * END_PROBABILITY_WEIGHT + len_prob_local.get(len(activity_sequence), 0) * LENGTH_PROBABILITY_WEIGHT)

    return product


def compute_average_duration(nr_activities_distinct, activities_per_day_local, activity_label_index_dict_local):
    avg_duration_local = np.zeros(nr_activities_distinct, int)
    activity_count_local = np.zeros(nr_activities_distinct, int)

    for i in range(len(activities_per_day_local)):
        for j in range(len(activities_per_day_local[i])):
            activity_count_local[activity_label_index_dict_local[activities_per_day_local[i][j][0]]] += 1

            avg_duration_local[activity_label_index_dict_local[activities_per_day_local[i][j][0]]] += \
                (activities_per_day_local[i][j][1].total_seconds() / SECONDS_PER_HOUR)

    avg_duration_local = [
        math.floor(avg_duration_local[i] / activity_count_local[i]) for i in range(nr_activities_distinct)
        if activity_count_local[i] != 0
    ]

    return np.array(avg_duration_local)


def find_start_and_end_activities(nr_activities_distinct, activities_per_day_local, activity_label_index_dict_local):
    start_likelihood_local, end_likelihood_local = np.zeros(nr_activities_distinct), np.zeros(nr_activities_distinct)

    for i in range(len(activities_per_day_local)):
        start_likelihood_local[activity_label_index_dict_local[activities_per_day_local[i][0][0]]] += 1
        end_likelihood_local[
            activity_label_index_dict_local[activities_per_day_local[i][len(activities_per_day_local[i]) - 1][0]]] += 1

    for i in range(nr_activities_distinct):
        start_likelihood_local[i] /= len(activities_per_day_local)
        end_likelihood_local[i] /= len(activities_per_day_local)

    return start_likelihood_local, end_likelihood_local


def calculate_best_day(markov_model_local, start_likelihood_local, end_likelihood_local,
                       activity_labels_local, len_prob_local):
    best_sequence_local = []

    best_likelihood = max(start_likelihood_local)
    max_index = np.where(start_likelihood_local == best_likelihood)[0][0]

    changed = True
    previous_best_likelihood = best_likelihood
    prev_activity_index = max_index
    while changed:
        best_sequence_local.append(activity_labels_local[prev_activity_index])
        changed = False
        q = 0
        if len(best_sequence_local) in len_prob_local:
            q = len_prob_local.get(len(best_sequence_local))
        best_likelihood *= (
                end_likelihood_local[prev_activity_index] * END_PROBABILITY_WEIGHT + q * LENGTH_PROBABILITY_WEIGHT)
        for i in range(len(activity_labels_local)):
            if best_likelihood < previous_best_likelihood * markov_model_local[prev_activity_index][i]:
                changed = True
                best_likelihood = previous_best_likelihood * markov_model_local[prev_activity_index][i]
                max_index = i

        previous_best_likelihood = best_likelihood
        prev_activity_index = max_index

    return best_sequence_local


def calculate_confidence_interval(baseline_local, activities_per_day_local,
                                  markov_model_local, activity_count_local, activity_label_index_dict_local):
    v = len(activities_per_day_local)
    baseline_entropy_local = compute_entropy(markov_model_local, activity_count_local, baseline_local,
                                             activity_label_index_dict_local)
    confidence_indices, sigma = 1, 0

    for i in range(v):
        day_entropy = compute_entropy(markov_model_local, activity_count_local, activities_per_day_local[i],
                                      activity_label_index_dict_local)
        sigma += (day_entropy - baseline_entropy_local) ** 2

    sigma /= v
    sigma = math.sqrt(sigma)

    delta_local = confidence_indices * sigma / math.sqrt(v)

    return baseline_entropy_local, delta_local


def separate_days_respecting_baseline(baseline_entropy_local, delta_local,
                                      activities_per_day_local, markov_model_local,
                                      activity_count_local, activity_label_index_dict_local,
                                      start_likelihood_local, end_likelihood_local, len_prob_local):
    appropriate_days, anomalous_days = [], []

    for i in range(len(activities_per_day_local)):
        day_entropy = compute_entropy(markov_model_local, activity_count_local, activities_per_day_local[i],
                                      activity_label_index_dict_local)
        print("\nDay:", i, " entropy: ", day_entropy,
              " Markov chain product:",
              markov_chain_product(markov_model_local, activities_per_day_local[i], activity_label_index_dict_local,
                                   start_likelihood_local, end_likelihood_local, len_prob_local))

        if abs(baseline_entropy_local - day_entropy) <= delta_local:
            appropriate_days.append(activities_per_day_local[i])
        else:
            anomalous_days.append(activities_per_day_local[i])

    return np.array(appropriate_days, dtype=object), np.array(anomalous_days, dtype=object)


def compare_days_duration(day1_local, day2_local):
    print("\nComparing:")
    print([k[1].total_seconds() / SECONDS_PER_HOUR for k in day1_local])
    print([k[1].total_seconds() / SECONDS_PER_HOUR for k in day2_local])

    i = 0
    j = 0
    similarity = 0
    sum_day1_squared = 0
    sum_day2_squared = 0
    while True:
        if i == len(day1_local) and j == len(day2_local):
            break
        if i < len(day1_local):
            a1 = day1_local[i]
        else:
            a1 = ("", datetime.timedelta(0))

        if j < len(day2_local):
            a2 = day2_local[i]
        else:
            a2 = ("", datetime.timedelta(0))

        similarity += (a1[1].total_seconds() / SECONDS_PER_HOUR) * (a2[1].total_seconds() / SECONDS_PER_HOUR)
        sum_day1_squared += (a1[1].total_seconds() / SECONDS_PER_HOUR) ** 2
        sum_day2_squared += (a2[1].total_seconds() / SECONDS_PER_HOUR) ** 2
        if i < len(day1_local):
            i += 1

        if j < len(day2_local):
            j += 1

    similarity /= (math.sqrt(sum_day1_squared) * math.sqrt(sum_day2_squared))

    return similarity


def get_length_probability(activities_per_day_local):
    len_prob = {}

    for i in range(len(activities_per_day_local)):
        if len(activities_per_day_local[i]) in len_prob:
            len_prob[len(activities_per_day_local[i])] += 1
        else:
            len_prob[len(activities_per_day_local[i])] = 1

    for i in len_prob:
        len_prob[i] = len_prob[i] / len(activities_per_day_local)

    return len_prob
