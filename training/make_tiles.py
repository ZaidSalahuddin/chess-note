"""
Makes the single square dataset used to train the piece classifier

Pastes every piece skin onto a light and a dark square of every board skin, and
cuts up the empty boards for the "empty" label. The result is one folder per label:
    tiles/train/white_king/skin07_board11_light_130px.png
    tiles/test/empty/board03_r0c1_dark_50px.png
Each tile is saved at one random size, since boards on screen come in all sizes

Run with: python training/make_tiles.py
"""
import random
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "chess-generator" / "ChessGenerator"
OUT = HERE / "tiles"

TILE = 50  # board images are 400x400, piece images are 50x50
SIZES = range(10, 301, 20)  # saved tile sizes in pixels: 10, 30, 50 ... 290
PIECE_SKINS = range(1, 33)
BOARD_SKINS = range(1, 29)

# these skins only go in the test set, so testing shows how well
# the model does on pieces it has never seen
TEST_PIECE_SKINS = {2, 12, 18, 20, 22, 30}
# same idea for the empty squares, which have no piece skin to split by
TEST_EMPTY_BOARDS = {3, 8, 14, 19, 25}

COLORS = {"w": "white", "b": "black"}
PIECES = {"k": "king", "q": "queen", "r": "rook", "b": "bishop", "n": "knight", "p": "pawn"}


# the top left square of a board is always light
def shade_of(row, col):
    return "light" if (row + col) % 2 == 0 else "dark"


def cut_square(board, row, col):
    return board.crop((col * TILE, row * TILE, (col + 1) * TILE, (row + 1) * TILE))


def save(tile, split, label, name, rng):
    size = rng.choice(SIZES)
    tile = tile.resize((size, size), Image.Resampling.LANCZOS)
    folder = OUT / split / label
    folder.mkdir(parents=True, exist_ok=True)
    tile.save(folder / f"{name}_{size}px.png")


def make_piece_tiles(boards, rng):
    squares = {"light": [], "dark": []}
    for row in range(8):
        for col in range(8):
            squares[shade_of(row, col)].append((row, col))

    for skin in PIECE_SKINS:
        split = "test" if skin in TEST_PIECE_SKINS else "train"
        for c, color in COLORS.items():
            for p, piece in PIECES.items():
                with Image.open(ASSETS / "pieces" / str(skin) / f"{p}_{c}.png") as file:
                    image = file.convert("RGBA")
                for number, board in boards.items():
                    for shade, options in squares.items():
                        # random square, since textured boards differ from square to square
                        tile = cut_square(board, *rng.choice(options))
                        tile.paste(image, (0, 0), image)
                        save(tile, split, f"{color}_{piece}", f"skin{skin:02}_board{number:02}_{shade}", rng)


def make_empty_tiles(boards, rng):
    for number, board in boards.items():
        split = "test" if number in TEST_EMPTY_BOARDS else "train"
        for row in range(8):
            for col in range(8):
                name = f"board{number:02}_r{row}c{col}_{shade_of(row, col)}"
                save(cut_square(board, row, col), split, "empty", name, rng)


def main():
    # leftovers from an older run could end up in both train and test
    if OUT.exists():
        sys.exit(f"{OUT} already exists, delete it first to remake the dataset")

    boards = {}
    for number in BOARD_SKINS:
        with Image.open(ASSETS / "boards" / f"{number}.png") as file:
            boards[number] = file.convert("RGB")

    rng = random.Random(0)  # fixed seed, so every run is identical
    make_piece_tiles(boards, rng)
    make_empty_tiles(boards, rng)

    for split in ("train", "test"):
        print(split)
        for folder in sorted((OUT / split).iterdir()):
            print(f"  {folder.name}: {len(list(folder.iterdir()))}")


if __name__ == "__main__":
    main()
