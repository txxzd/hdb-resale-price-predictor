import pandas as pd


def edit_features(df):
    """
    Transform text features (month, remaining lease, storey range) into numerical features
    """
    df = df.copy()
    d = pd.to_datetime(df["month"])
    df["months_since_2017"] = (d.dt.year - 2017) * 12 + d.dt.month - 1
    lease = df["remaining_lease"].str.extract(r"(\d+) years?(?: (\d+) months?)?").fillna("0").astype(int)
    df["remaining_lease_months"] = lease[0] * 12 + lease[1]
    df["storey_mid"] = df["storey_range"].str.split(" TO ").apply(lambda x: (int(x[0]) + int(x[1])) / 2)
    return df
