import datetime


def parse_input_data(activity_list):
    activity_labels_local = []
    activities_per_day_local = []
    current_day_activities = []
    current_day = 0

    for row in activity_list:
        if row['name'] not in activity_labels_local:
            activity_labels_local.append(row['name'])

        dateS = datetime.datetime.strptime(row['startTime'], '%Y-%m-%dT%H:%M')  # first timestamp
        dateE = datetime.datetime.strptime(row['endTime'], '%Y-%m-%dT%H:%M')  # second timestamp
        activity_label_duration_tuple = (row['name'], dateE - dateS)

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


def prepare_output_data(anomalous_days_datetime_tuples):
    # anomalous_days = []
    # for anomalous_day in anomalous_days_datetime_tuples:
    #     anomalous_days.append([activity_name for (activity_name, _) in anomalous_day])

    return [{
        'activities': [activity_name for (activity_name, _) in anomalous_day]
    } for anomalous_day in anomalous_days_datetime_tuples]
