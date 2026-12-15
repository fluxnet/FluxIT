def apply(cfg, md, df, res):
    d = df.copy()
    for col in ["U", "V", "W"]:
        if col in d.columns:
            d[col] = d[col] * 2
    res = res or {}
    res["double_wind_applied"] = True
    return cfg, md, d, res
