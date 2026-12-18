import pandas as pd

from train.sites_pred.core25 import ESM, STATIC


def by_site(frame):
    if frame.empty or frame.site_id.isna().any() or not frame.site_id.is_unique:
        raise ValueError("Expected nonempty, unique site IDs")
    return frame.set_index("site_id")


def model_input(table):
    ann = table.uniprot_thiol_annotation
    if ann.isna().any():
        raise ValueError("Missing UniProt thiol annotations")
    table["uniprot_is_disulfide"] = ann.eq("disulfide").astype("int8")
    return table[ESM + STATIC].reset_index()


def prepare(features, geometry, sites=None):
    table = by_site(pd.read_parquet(features))
    if sites is not None:
        ids = by_site(pd.read_table(sites, usecols=["site_id"])).index
        table = table.loc[ids]
    extra = [name for name in STATIC if name not in table and name != "uniprot_is_disulfide"]
    geom = by_site(pd.read_table(geometry, usecols=["site_id", *extra]))
    # Keep one row per site even when no structure is available.
    table = table.join(geom.loc[table.index], validate="one_to_one")
    return model_input(table)
