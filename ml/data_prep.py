import pandas as pd
def aggregate_sample_to_csv(src_csv, out_csv="sample_data.csv"):
    df = pd.read_csv(src_csv, parse_dates=["date"])
    # ensure columns: sku,date,units_sold
    df = df.groupby(["sku","date"]).sum().reset_index()
    df.to_csv(out_csv, index=False)