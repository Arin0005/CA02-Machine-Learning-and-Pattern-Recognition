"""Garage-absence treatment from the CA02 training notebook."""


def apply_absence_rules(frame):
    result = frame.copy()
    no_garage = result["Garage Type"].eq("NA")
    result.loc[no_garage, "Garage Yr Blt"] = 0.0
    return result
