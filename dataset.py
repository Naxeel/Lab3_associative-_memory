from dataclasses import dataclass
from typing import List


@dataclass
class AnimalRecord:
    name: str
    weight_kg: float
    height_cm: float
    speed_kmh: float
    lifespan_years: float
    activity_level: str
    trainability: str
    habitat: str
    diet: str
    animal_class: str
    has_fur: str


def build_dataset() -> List[AnimalRecord]:
    return [
        AnimalRecord("Lion", 190, 120, 80, 15, "high", "medium", "land", "carnivore", "mammal", "yes"),
        AnimalRecord("Tiger", 220, 110, 65, 18, "high", "medium", "land", "carnivore", "mammal", "yes"),
        AnimalRecord("Wolf", 45, 75, 60, 13, "high", "high", "land", "carnivore", "mammal", "yes"),
        AnimalRecord("Fox", 9, 40, 50, 9, "high", "medium", "land", "omnivore", "mammal", "yes"),
        AnimalRecord("Bear", 300, 150, 56, 25, "medium", "low", "land", "omnivore", "mammal", "yes"),
        AnimalRecord("Elephant", 5000, 300, 40, 65, "low", "medium", "land", "herbivore", "mammal", "no"),
        AnimalRecord("Horse", 420, 165, 70, 28, "high", "high", "land", "herbivore", "mammal", "yes"),
        AnimalRecord("Cow", 650, 145, 40, 20, "low", "medium", "land", "herbivore", "mammal", "yes"),
        AnimalRecord("Goat", 55, 70, 25, 14, "medium", "high", "land", "herbivore", "mammal", "yes"),
        AnimalRecord("Rabbit", 2.5, 25, 40, 8, "high", "medium", "land", "herbivore", "mammal", "yes"),
        AnimalRecord("Dolphin", 200, 250, 55, 30, "high", "high", "water", "carnivore", "mammal", "no"),
        AnimalRecord("Whale", 30000, 1500, 50, 80, "low", "low", "water", "carnivore", "mammal", "no"),
        AnimalRecord("Seal", 110, 110, 35, 20, "medium", "medium", "water", "carnivore", "mammal", "no"),
        AnimalRecord("Penguin", 30, 70, 10, 20, "medium", "low", "water", "carnivore", "bird", "no"),
        AnimalRecord("Eagle", 6, 80, 160, 22, "high", "medium", "air", "carnivore", "bird", "no"),
        AnimalRecord("Parrot", 1.2, 35, 24, 45, "medium", "high", "air", "omnivore", "bird", "no"),
        AnimalRecord("Owl", 2, 60, 65, 18, "medium", "medium", "air", "carnivore", "bird", "no"),
        AnimalRecord("Pigeon", 0.35, 25, 80, 6, "high", "low", "air", "omnivore", "bird", "no"),
        AnimalRecord("Sparrow", 0.03, 16, 46, 4, "high", "low", "air", "omnivore", "bird", "no"),
        AnimalRecord("Chicken", 2.8, 40, 14, 8, "low", "medium", "land", "omnivore", "bird", "no"),
        AnimalRecord("Duck", 1.4, 45, 65, 10, "medium", "medium", "water", "omnivore", "bird", "no"),
        AnimalRecord("Crocodile", 500, 500, 25, 70, "low", "low", "water", "carnivore", "reptile", "no"),
        AnimalRecord("Snake", 8, 120, 20, 12, "medium", "low", "land", "carnivore", "reptile", "no"),
        AnimalRecord("Turtle", 120, 60, 1, 90, "low", "low", "water", "omnivore", "reptile", "no"),
        AnimalRecord("Iguana", 5, 50, 21, 15, "medium", "low", "land", "herbivore", "reptile", "no"),
        AnimalRecord("Salmon", 4, 75, 22, 8, "high", "low", "water", "omnivore", "fish", "no"),
        AnimalRecord("Shark", 900, 600, 56, 30, "high", "low", "water", "carnivore", "fish", "no"),
        AnimalRecord("Goldfish", 0.2, 8, 3, 7, "low", "low", "water", "omnivore", "fish", "no"),
        AnimalRecord("Carp", 2.1, 40, 10, 20, "low", "low", "water", "omnivore", "fish", "no"),
        AnimalRecord("Cat", 4.5, 25, 48, 16, "high", "high", "land", "carnivore", "mammal", "yes"),
        AnimalRecord("Dog", 20, 55, 45, 13, "high", "high", "land", "omnivore", "mammal", "yes"),
        AnimalRecord("Hamster", 0.12, 7, 10, 3, "high", "medium", "land", "omnivore", "mammal", "yes"),
        AnimalRecord("Giraffe", 1200, 520, 60, 25, "medium", "low", "land", "herbivore", "mammal", "yes"),
        AnimalRecord("Zebra", 380, 140, 64, 20, "high", "medium", "land", "herbivore", "mammal", "yes"),
        AnimalRecord("Hippo", 1500, 160, 30, 45, "low", "low", "water", "herbivore", "mammal", "no"),
        AnimalRecord("Camel", 600, 210, 65, 40, "medium", "medium", "land", "herbivore", "mammal", "yes"),
    ]
