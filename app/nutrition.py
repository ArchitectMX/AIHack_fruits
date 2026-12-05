"""USDA SR Legacy values per 100 g of edible raw fruit."""
import math

VALUES = {
    "apple": (171688, 52, 0.26, 0.17, 13.81),
    "banana": (173944, 89, 1.09, 0.33, 22.84),
    "pear": (169118, 57, 0.36, 0.14, 15.23),
    "orange": (169097, 47, 0.94, 0.12, 11.75),
}


def portion(grams):
    totals = dict(kcal=0., protein=0., fat=0., carbs=0.)
    for name, mass in grams.items():
        if name not in VALUES or isinstance(mass, bool) or not isinstance(mass, (int, float)):
            raise ValueError("Некорректная масса продукта.")
        if not math.isfinite(mass) or mass < 0:
            raise ValueError("Масса должна быть конечным неотрицательным числом.")
        for key, value in zip(totals, VALUES[name][1:]):
            totals[key] += value * mass / 100
    return dict(grams=grams, totals=totals, source="USDA FoodData Central · SR Legacy",
                per_100g={name: list(VALUES[name]) for name in grams})
