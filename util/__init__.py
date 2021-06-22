import datetime


def parse_input_data(activity_list):
    activity_labels_local = []
    activities_per_day_local = []
    activities_per_day_with_timestamps = []
    current_day_activities = []
    current_day_activities_with_timestamp = []
    current_day = 0

    for row in activity_list:
        if row['name'] not in activity_labels_local:
            activity_labels_local.append(row['name'])

        dateS = datetime.datetime.strptime(row['startTime'], '%Y-%m-%dT%H:%M')  # first timestamp
        dateE = datetime.datetime.strptime(row['endTime'], '%Y-%m-%dT%H:%M')  # second timestamp
        activity_label_duration_tuple = (row['name'], dateE - dateS)
        activity_label_duration_tuple_with_timestamp = (row['name'], row['startTime'], row['endTime'])

        if current_day == 0:  # assign current day for first pass
            current_day = dateS.day

        if current_day == dateS.day:  # add activity tuple to current day list of activities
            current_day_activities.append(activity_label_duration_tuple)
            current_day_activities_with_timestamp.append(activity_label_duration_tuple_with_timestamp)
        else:  # update activity matrix and current day
            current_day = dateS.day
            activities_per_day_local.append(current_day_activities)
            activities_per_day_with_timestamps.append(current_day_activities_with_timestamp)
            current_day_activities = [activity_label_duration_tuple]
            current_day_activities_with_timestamp = [activity_label_duration_tuple_with_timestamp]

    activities_per_day_local.append(current_day_activities)  # append last day to activity matrix
    activities_per_day_with_timestamps.append(current_day_activities_with_timestamp)

    return activity_labels_local, activities_per_day_local, activities_per_day_with_timestamps


def prepare_output_data(anomaly_check_activities_per_day_with_timestamp_local, anomalous_days_indices):
    # return [{
    #     'activities': [activity_name for (activity_name, _) in anomalous_day]
    # } for anomalous_day in anomalous_days_datetime_tuples]
    payload = []

    for day_index in anomalous_days_indices:
        for activity_timestamp_tuple in anomaly_check_activities_per_day_with_timestamp_local[day_index]:
            payload.append({
                'name': activity_timestamp_tuple[0],
                'startTime': activity_timestamp_tuple[1],
                'endTime': activity_timestamp_tuple[2]
            })

    return payload
