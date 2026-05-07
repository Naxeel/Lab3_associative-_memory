import numpy as np

from dataset import AnimalRecord, build_dataset
from encoding import FeatureEncoder
from model import Autoencoder


def print_record(title: str, record: AnimalRecord) -> None:
    print(f"\n{title}")
    print(
        f"{record.name:10s} | weight={record.weight_kg:7.2f} kg | height={record.height_cm:7.2f} cm | "
        f"speed={record.speed_kmh:6.2f} km/h | lifespan={record.lifespan_years:6.2f} years | "
        f"activity={record.activity_level:6s} | trainability={record.trainability:6s} | "
        f"habitat={record.habitat:5s} | diet={record.diet:9s} | class={record.animal_class:7s} | fur={record.has_fur}"
    )


def add_noise(x: np.ndarray, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = np.copy(x)
    noisy[0, 0:4] = np.clip(noisy[0, 0:4] + rng.normal(0, 0.08, 4), 0.0, 1.0)
    noisy[0, 4] = 0.5
    noisy[0, 6:9] = np.array([1 / 3, 1 / 3, 1 / 3])
    return noisy


def build_noisy_training_inputs(x_train: np.ndarray, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = np.copy(x_train)
    noisy[:, 0:4] = np.clip(noisy[:, 0:4] + rng.normal(0, 0.03, noisy[:, 0:4].shape), 0.0, 1.0)
    flip_mask = rng.random(noisy[:, 4:6].shape) < 0.12
    noisy[:, 4:6] = np.where(flip_mask, 1.0 - noisy[:, 4:6], noisy[:, 4:6])
    return noisy


def nearest_memory_index(restored_vector: np.ndarray, memory_bank: np.ndarray) -> int:
    distances = np.sum((memory_bank - restored_vector) ** 2, axis=1)
    return int(np.argmin(distances))


def main() -> None:
    records = build_dataset()
    encoder = FeatureEncoder(records)
    x_train = np.vstack([encoder.encode(r) for r in records])

    print("Autoassociative memory task: animals")
    print(f"Training examples: {len(records)}")
    print(f"Feature vector size: {encoder.feature_size}")
    print("Model architecture: 17 -> 12 -> 6 -> 12 -> 17")

    x_input = np.vstack([x_train, build_noisy_training_inputs(x_train)])
    y_target = np.vstack([x_train, x_train])

    net = Autoencoder(input_size=encoder.feature_size, hidden_size=12, bottleneck_size=6, seed=42)
    net.train(x_input, y_target, epochs=5000, lr=0.08)

    reconstructed = net.reconstruct(x_train)
    train_mse = float(np.mean((reconstructed - x_train) ** 2))
    print(f"\nFinal train MSE: {train_mse:.6f}")

    original = next(r for r in records if r.name == "Dog")
    x_original = encoder.encode(original).reshape(1, -1)
    x_noisy = add_noise(x_original)
    x_restored = net.reconstruct(x_noisy)
    best_match_idx = nearest_memory_index(x_restored[0], x_train)
    recovered_from_memory = records[best_match_idx]

    decoded_original = encoder.decode(x_original[0], "Dog")
    decoded_noisy = encoder.decode(x_noisy[0], "NoisyInput")
    decoded_restored = encoder.decode(encoder.encode(recovered_from_memory), f"Recovered:{recovered_from_memory.name}")

    print_record("Original sample", decoded_original)
    print_record("Noisy sample", decoded_noisy)
    print_record("Restored by autoassociative network", decoded_restored)

    code = net.compress(x_original)
    decompressed = net.decompress(code)
    decoded_decompressed = encoder.decode(decompressed[0], "Decompressed")

    print("\nCompression / decompression demo")
    print(f"Input vector length: {x_original.shape[1]}")
    print(f"Bottleneck code length: {code.shape[1]}")
    print(f"Compression ratio: {x_original.shape[1] / code.shape[1]:.2f}x")
    print(f"Latent code: {np.round(code[0], 4)}")
    print_record("Decoded after decompress", decoded_decompressed)


if __name__ == "__main__":
    main()
