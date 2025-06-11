import ast
import pandas as pd
import numpy as np

def parse_all_attributes_train_test(df_train, df_test, column="attributes"):
    def safe_parse(val):
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return {}

    def flatten_dict(d, parent_key='', sep='_'):
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, str) and v.strip().startswith('{'):
                try:
                    v = ast.literal_eval(v)
                except Exception:
                    pass
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    def clean_value(v):
        if isinstance(v, str):
            v = v.strip()
            if v.lower() in ["true", "false"]:
                return int(v.lower() == "true")
            if v.startswith("u'") or v.startswith('"u\''):
                v = v[2:].strip("'\"")
        try:
            return int(v)
        except:
            return v

    parsed_train = df_train[column].fillna('{}').apply(safe_parse)
    flat_dicts_train = parsed_train.apply(flatten_dict)
    attributes_train = pd.json_normalize(flat_dicts_train)
    for col in attributes_train.columns:
        attributes_train[col] = attributes_train[col].apply(clean_value)

    parsed_test = df_test[column].fillna('{}').apply(safe_parse)
    flat_dicts_test = parsed_test.apply(flatten_dict)
    attributes_test = pd.json_normalize(flat_dicts_test)
    for col in attributes_test.columns:
        attributes_test[col] = attributes_test[col].apply(clean_value)

    for col in ['RestaurantsAttire', 'Alcohol', 'WiFi', 'NoiseLevel', 'Smoking']:
        if col not in attributes_train.columns:
            attributes_train[col] = np.nan
        if col not in attributes_test.columns:
            attributes_test[col] = np.nan

        attributes_train[col] = (
            attributes_train[col]
            .astype(str)
            .str.replace("'", "", regex=False)
            .replace('nan', None)
            .astype('category')
            .cat.codes
        )
        cat_type = attributes_train[col].astype('category').cat.categories
        attributes_test[col] = (
            attributes_test[col]
            .astype(str)
            .str.replace("'", "", regex=False)
            .replace('nan', None)
            .astype(pd.CategoricalDtype(categories=cat_type))
            .cat.codes
        )

    threshold = 0.98 * len(attributes_train)
    keep_cols = [col for col in attributes_train.columns
                 if attributes_train[col].value_counts(dropna=False).iloc[0] < threshold and attributes_train[col].isnull().mean() < 0.98]
    attributes_train = attributes_train[keep_cols]
    attributes_test = attributes_test.reindex(columns=keep_cols, fill_value=np.nan)

    attributes_train = attributes_train.apply(pd.to_numeric, errors='coerce')
    attributes_test = attributes_test.apply(pd.to_numeric, errors='coerce')

    attributes_train = attributes_train.fillna(0)
    attributes_test = attributes_test.fillna(0)

    return attributes_train, attributes_test
