import os

from flask import Flask, jsonify
from flask import request

from util import parse_input_data, prepare_output_days, prepare_output_baseline, prepare_output_baseline2
from util.markov_anomaly_detector import *
from util.markov_constants import *
import util.approach2 as app2

app = Flask(__name__)


@app.route('/check-anomaly', methods=['POST'])
def check_for_anomalies():
    routine_labels, routine_activities_per_day, _ = parse_input_data(request.json['routine-data'])
    anomaly_check_labels, anomaly_check_activities_per_day, anomaly_check_activities_per_day_with_timestamp = \
        parse_input_data(request.json['anomaly-check-data'])
    activity_labels = list(set(routine_labels) | set(anomaly_check_labels))
    activity_label_index_dict = {k: v for v, k in enumerate(activity_labels)}
    markov_model, activity_count = compute_markov_model(len(activity_labels),
                                                        routine_activities_per_day,
                                                        activity_label_index_dict)
    start_likelihood, end_likelihood = find_start_and_end_activities(len(activity_labels),
                                                                     routine_activities_per_day,
                                                                     activity_label_index_dict)
    len_median = get_length_median(routine_activities_per_day)
    baseline_day = calculate_best_day(markov_model, start_likelihood, end_likelihood,
                                      activity_labels, len_median, False)
    if np.interp(len(baseline_day), [0, len_median], [LENGTH_PROBABILITY_WEIGHT, 0]) > LENGTH_MEDIAN_DEVIATION:
        baseline_day = calculate_best_day(markov_model, start_likelihood, end_likelihood,
                                          activity_labels, len_median, True)
    baseline_day_duration_tuples = \
        [(baseline_activity, datetime.timedelta(hours=1)) for baseline_activity in baseline_day]
    baseline_entropy, delta = calculate_confidence_interval(baseline_day_duration_tuples, routine_activities_per_day,
                                                            markov_model,
                                                            activity_count, activity_label_index_dict)
    time_based_anomaly_detection_days, _, _, _, _ = \
        classify_using_ordering_dimension(baseline_entropy, delta, routine_activities_per_day,
                                          markov_model, activity_count, activity_label_index_dict)
    days_respecting_baseline, days_respecting_baseline_indices, order_dimension_anomalous_days, confidence_interval, entropies = \
        classify_using_ordering_dimension(baseline_entropy, delta, anomaly_check_activities_per_day,
                                          markov_model, activity_count, activity_label_index_dict)
    print("Confidence interval: " + str(confidence_interval))
    [print(f"Entropy: {entropy} | Day: {day}", entropy, day) for entropy, day in entropies]
    time_dimension_anomalous_days = []
    if len(time_based_anomaly_detection_days) != 0 and len(days_respecting_baseline) != 0:
        time_dimension_anomalous_days = \
            classify_using_time_dimension(len(activity_labels), time_based_anomaly_detection_days,
                                          activity_label_index_dict, days_respecting_baseline)
    anomalous_days_payload = \
        prepare_output_days(anomaly_check_activities_per_day_with_timestamp,
                            order_dimension_anomalous_days,
                            list(map(lambda x: days_respecting_baseline_indices[x], time_dimension_anomalous_days)))
    baseline_payload = prepare_output_baseline(
        augment_baseline_with_duration(baseline_day, activity_label_index_dict,
                                       len(activity_labels), time_based_anomaly_detection_days))

    return jsonify(anomalous_days_payload + baseline_payload)


@app.route('/baseline', methods=['POST'])
def test_baseline_detection():
    routine_labels, routine_activities_per_day, _ = parse_input_data(request.json['routine-data'])
    activity_labels = list(set(routine_labels))
    activity_label_index_dict = {k: v for v, k in enumerate(activity_labels)}
    markov_model, activity_count = compute_markov_model(len(activity_labels),
                                                        routine_activities_per_day,
                                                        activity_label_index_dict)
    start_likelihood, end_likelihood = find_start_and_end_activities(len(activity_labels),
                                                                     routine_activities_per_day,
                                                                     activity_label_index_dict)
    len_median = get_length_median(routine_activities_per_day)
    baseline_day = calculate_best_day(markov_model, start_likelihood, end_likelihood,
                                      activity_labels, len_median, False)

    if np.interp(len(baseline_day), [0, len_median], [LENGTH_PROBABILITY_WEIGHT, 0]) > LENGTH_MEDIAN_DEVIATION:
        baseline_day = calculate_best_day(markov_model, start_likelihood, end_likelihood,
                                          activity_labels, len_median, True)

    app2.set_global_metrics(activity_labels, routine_activities_per_day, activity_label_index_dict, markov_model, activity_count, start_likelihood, end_likelihood)
    f1 = app2.calculate_single_fitness(baseline_day)
    simpleGA, _ = app2.first_approach_p(40, 60)
    f2 = simpleGA[0][1]
    dynamicOP, _ = app2.dynamic_application_of_operators_p(30, 50)
    f3 = dynamicOP[0][1]
    clusteringGA, _ = app2.elitism_with_clustering_p(30, 50)
    f4 = clusteringGA[0][1]

    baseline_day = [(act, datetime.timedelta(minutes=int(15*60/len(baseline_day)))) for act in baseline_day]
    simpleGA = [(act, datetime.timedelta(minutes=int(15*60/len(simpleGA)))) for act in simpleGA[0][0]]
    dynamicOP = [(act, datetime.timedelta(minutes=int(15*60/len(dynamicOP)))) for act in dynamicOP[0][0]]
    clusteringGA = [(act, datetime.timedelta(minutes=int(15*60/len(clusteringGA)))) for act in clusteringGA[0][0]]

    baseline_payload = prepare_output_baseline2(baseline_day, 2000, f1)
    simpleGA_payload = prepare_output_baseline2(simpleGA, 2001 , f2)
    dynamicOP_payload = prepare_output_baseline2(dynamicOP, 2002, f3)
    clusteringGA_payload = prepare_output_baseline2(clusteringGA, 2003, f4)

    r = jsonify(baseline_payload + simpleGA_payload + dynamicOP_payload + clusteringGA_payload)
    return jsonify(baseline_payload + simpleGA_payload + dynamicOP_payload + clusteringGA_payload)


if __name__ == "__main__":
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0:$PORT')
