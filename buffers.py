"""Buffer arithmetic. The LLM never does these calculations."""

# g/mol for the exact form named. Check the label on your bottle.
MOLECULAR_WEIGHTS = {"tris base": 121.14, "sodium chloride": 58.44,
                     "edta disodium dihydrate": 372.24}
TO_MOLAR = {"M": 1.0, "mM": 1e-3, "uM": 1e-6}


def grams_needed(mol_weight, molar, ml):
    if mol_weight <= 0 or molar < 0 or ml < 0:
        raise ValueError("Values must be positive.")
    return mol_weight * molar * ml / 1000


def stock_volume(stock, final, final_ml):
    if stock <= 0 or final < 0 or final_ml < 0:
        raise ValueError("Values must be positive.")
    if final > stock:
        raise ValueError("Final concentration cannot exceed the stock.")
    return final * final_ml / stock
