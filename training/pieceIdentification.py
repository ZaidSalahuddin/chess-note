#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#import pandas as pd
import tensorflow as tf


# In[ ]:


from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(0)  # makes runs repeatable

print("tensorflow", tf.__version__)
print("devices:", tf.config.list_physical_devices())


# In[ ]:


IMAGE_SIZE = 64   # every tile gets resized to 64x64
NUM_CLASSES = 13  # 6 white pieces, 6 black pieces, and empty

model = keras.Sequential([
    keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3)),
    # randomly moves and resizes each tile by up to 10%, so it does not rely on perfect alignment
    # these only run during training, they do nothing when testing or using the model
    layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
    layers.RandomZoom(0.1, fill_mode="nearest"),

    layers.Rescaling(1 / 255),  # pixels go from 0-255 to 0-1

    # each conv layer looks for patterns, each pooling layer halves the image
    # early layers find edges, later ones find shapes like a crown or a horse head
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    # turn the patterns into a decision
    layers.Flatten(),
    layers.Dropout(0.4),  # randomly ignores some values in training, so it memorises less
    layers.Dense(128, activation="relu"),
    layers.Dense(NUM_CLASSES, activation="softmax"),  # one probability per class
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",  # for labels that are numbers, 0 to 12
    metrics=["accuracy"],
)
model.summary()


# In[ ]:


from pathlib import Path

TILES = Path("tiles")
MIN_TILE = 30  # skips the 10px tiles, they are too blurry to learn from
BATCH = 64

# these piece skins are held out of training, to check the model on pieces it has not seen
# empty squares have no piece skin, so they are held out by board instead
VAL_PIECE_SKINS = {5, 11, 17, 27}
VAL_EMPTY_BOARDS = {5, 12, 22}

# a label is the position of the folder name in this list, so black_bishop is 0
CLASSES = sorted(folder.name for folder in (TILES / "train").iterdir())


# file names look like skin07_board11_light_130px.png or board03_r0c1_dark_50px.png
def tile_size(path):
    return int(path.stem.split("_")[-1].removesuffix("px"))


def is_validation(path):
    first = path.stem.split("_")[0]
    if first.startswith("skin"):
        return int(first.removeprefix("skin")) in VAL_PIECE_SKINS
    return int(first.removeprefix("board")) in VAL_EMPTY_BOARDS


def list_tiles(split):
    return [p for p in sorted((TILES / split).glob("*/*.png")) if tile_size(p) >= MIN_TILE]


def load_tile(path, label):
    image = tf.io.decode_png(tf.io.read_file(path), channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE), antialias=True)
    return image, label


def make_dataset(files, shuffle=False):
    paths = [str(p) for p in files]
    labels = [CLASSES.index(p.parent.name) for p in files]
    data = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        data = data.shuffle(len(files))  # new order every epoch
    data = data.map(load_tile, num_parallel_calls=tf.data.AUTOTUNE)
    return data.batch(BATCH).prefetch(tf.data.AUTOTUNE)


train_files = [p for p in list_tiles("train") if not is_validation(p)]
val_files = [p for p in list_tiles("train") if is_validation(p)]
test_files = list_tiles("test")

train_data = make_dataset(train_files, shuffle=True)
val_data = make_dataset(val_files)
test_data = make_dataset(test_files)  # only for the final score

print(CLASSES)
print("train", len(train_files), "| validation", len(val_files), "| test", len(test_files))


# In[ ]:


EPOCHS = 50  # the most it will do, it usually stops earlier

# stops once val_loss has not improved for 4 epochs, and goes back to the best epoch
stop_early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[stop_early],
)


# In[ ]:


# saved before testing, so the trained model is safe even if a later cell fails
model.save("piece_model.keras")

# the model only outputs numbers, so keep the class order with it
Path("piece_classes.txt").write_text("\n".join(CLASSES))


# In[ ]:


import matplotlib.pyplot as plt
import numpy as np

# the test skins were never used in training or validation, so this is the honest score
truth = np.array([CLASSES.index(p.parent.name) for p in test_files])
probabilities = model.predict(test_data)
guesses = probabilities.argmax(axis=1)  # the class it is most sure about

print(f"test accuracy: {(guesses == truth).mean():.2%}")

# how many of each piece it got right
for i, name in enumerate(CLASSES):
    print(f"  {name:13} {(guesses[truth == i] == i).mean():.2%}")

# show some of the mistakes
wrong = np.flatnonzero(guesses != truth)
print(len(wrong), "wrong out of", len(truth))

shown = np.random.default_rng(0).permutation(wrong)[:16]
fig, axes = plt.subplots(2, 8, figsize=(15, 5))
for ax in axes.flat:
    ax.axis("off")
for ax, i in zip(axes.flat, shown):
    ax.imshow(plt.imread(test_files[i]))
    ax.set_title(f"{CLASSES[truth[i]]}\nsaid {CLASSES[guesses[i]]}\n{probabilities[i].max():.0%} sure", fontsize=8)
plt.show()


# In[ ]:


# full analysis: prints the numbers, and saves the graphs in the results folder
# the graphs are saved as files because a server has no screen to show them on
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
correct = guesses == truth
confidence = probabilities.max(axis=1)


def heading(text):
    print(f"\n=== {text} ===")


# --- training ---
log = history.history
best = int(np.argmin(log["val_loss"]))  # the epoch the weights were restored from

heading("training")
print(f"epochs run: {len(log['loss'])}, best epoch: {best + 1}")
print(f"train accuracy:      {log['accuracy'][best]:.2%}")
print(f"validation accuracy: {log['val_accuracy'][best]:.2%}")
print(f"test accuracy:       {correct.mean():.2%}")

figure, axes = plt.subplots(1, 2, figsize=(12, 4))
epochs = range(1, len(log["loss"]) + 1)
for ax, name in zip(axes, ("accuracy", "loss")):
    ax.plot(epochs, log[name], color=BLUE, linewidth=2, label="train")
    ax.plot(epochs, log["val_" + name], color=ORANGE, linewidth=2, label="validation")
    ax.axvline(best + 1, color=GRAY, linewidth=1, linestyle=":", label="best epoch")
    ax.set_title(name)
    ax.set_xlabel("epoch")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
figure.savefig(RESULTS / "training.png", dpi=150, bbox_inches="tight")
plt.show()

# --- confusion matrix, rows are the real piece and columns are what the model said ---
matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
np.add.at(matrix, (truth, guesses), 1)

# short names so it fits in a terminal: wK is white king, bN is black knight
SHORT = ["--" if name == "empty" else name[0] + ("N" if "knight" in name else name.split("_")[1][0].upper()) for name in CLASSES]

heading("confusion matrix (rows = real, columns = guess)")
print("     " + "".join(f"{name:>5}" for name in SHORT))
for name, row in zip(SHORT, matrix):
    print(f"{name:>5}" + "".join(f"{count or '.':>5}" for count in row))

figure, ax = plt.subplots(figsize=(9, 9))
share = matrix / matrix.sum(axis=1, keepdims=True)
ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
for row, col in zip(*np.nonzero(matrix)):
    ax.text(col, row, matrix[row, col], ha="center", va="center", fontsize=9,
            color="white" if share[row, col] > 0.5 else "#191919")
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
ax.set_yticks(range(len(CLASSES)), CLASSES)
ax.set_xlabel("guess")
ax.set_ylabel("real")
ax.set_title("confusion matrix")
figure.savefig(RESULTS / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# --- scores per class ---
# precision: when it says white king, how often is it right
# recall: out of all the real white kings, how many did it find
heading("scores per class")
print(f"{'':13} {'precision':>9} {'recall':>9} {'f1':>9}")
for i, name in enumerate(CLASSES):
    hits = matrix[i, i]
    precision = hits / max(matrix[:, i].sum(), 1)
    recall = hits / max(matrix[i].sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    print(f"{name:13} {precision:9.1%} {recall:9.1%} {f1:9.1%}")

# --- what kind of mistakes ---
heading("most common mistakes")
mistakes = matrix.copy()
np.fill_diagonal(mistakes, 0)
for spot in np.argsort(mistakes, axis=None)[::-1][:10]:
    row, col = np.unravel_index(spot, mistakes.shape)
    if mistakes[row, col]:
        print(f"{mistakes[row, col]:4}x  {CLASSES[row]} -> {CLASSES[col]}")

colors = np.array([name.split("_")[0] for name in CLASSES])
kinds = np.array([name.split("_")[-1] for name in CLASSES])
wrong_color_only = ~correct & (kinds[truth] == kinds[guesses])
wrong_piece_only = ~correct & (colors[truth] == colors[guesses])
print(f"right piece, wrong color: {wrong_color_only.sum()}")
print(f"right color, wrong piece: {wrong_piece_only.sum()}")
print(f"everything else:          {(~correct & ~wrong_color_only & ~wrong_piece_only).sum()}")


# --- where it struggles ---
def print_groups(groups):
    for group in np.unique(groups):
        inside = groups == group
        print(f"{group!s:>8}: {correct[inside].mean():7.2%}  ({inside.sum()} tiles)")


heading("accuracy by piece skin (all unseen in training)")
print_groups(np.array([p.stem.split("_")[0] if p.parent.name != "empty" else "empty" for p in test_files]))

heading("accuracy by tile size in pixels")
print_groups(np.array([tile_size(p) for p in test_files]))

heading("how sure it is")
print(f"when right: {confidence[correct].mean():.1%} sure on average")
if (~correct).any():
    print(f"when wrong: {confidence[~correct].mean():.1%} sure on average")

# the mistakes picture was made in the testing cell
fig.savefig(RESULTS / "mistakes.png", dpi=150, bbox_inches="tight")
print("\ngraphs saved in", RESULTS.resolve())

