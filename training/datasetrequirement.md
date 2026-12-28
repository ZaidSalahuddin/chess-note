# Piece classifier: dataset, model and results


## Where things stand
- The best model so far is `piece_model.keras`, from run 6 below: **94.3% on the test tiles**
- `trained.ipynb` and the graphs in `results/` are from the same run, so everything matches
- 227 of its 229 mistakes are on one unusual skin (18). It is 99.7% or better on the other five unseen skins
- It has **not been tested on real screenshots yet**, only on tiles made by `make_tiles.py`

## Files

| File | What it is |
|---|---|
| `pieceIdentification.ipynb` | The real code: model, data loading, training, testing, analysis. Only edit this one |
| `trained.ipynb` | Copy of the notebook with its output, remade by each Docker run |
| `piece_model.keras` | The trained model |
| `piece_classes.txt` | The class order. The model only outputs numbers, so keep the two together |
| `results/` | Graphs: `training.png`, `confusion_matrix.png`, `mistakes.png` |
| `make_tiles.py` | Makes the dataset |
| `source_images.zip` | The piece and board images that `make_tiles.py` needs |
| `tiles/` | The dataset. Not in git (505 MB) |

## Dataset

Every piece skin is pasted onto a random light and a random dark square of every board skin.
Empty squares are cut straight from the boards.

- 32 piece skins and 28 board skins, from https://github.com/koryakinp/chess-generator
  (no license file seen there, so check before sharing the images publicly)
- 13 classes, in alphabetical order: `black_bishop` is 0, `empty` is 6, `white_rook` is 12
- 23,296 tiles: 18,944 in `train`, 4,352 in `test`
- Each tile is saved at one random size: 10, 30, 50 ... 290px
- The random seed is fixed, so remaking the tiles gives the same dataset

Names look like `train/white_king/skin07_board11_light_130px.png` and
`test/empty/board03_r0c1_dark_50px.png`.

### How it is split

Whole skins are held out, so the scores show how it does on pieces it has never seen.
A random split would put the same skin on both sides and make the score look too good.

| Set | Piece skins | Boards for empty squares | Tiles used |
|---|---|---|---|
| Train | the other 22 | the other 20 | 14,967 |
| Validation | 5, 11, 17, 27 | 5, 12, 22 | 2,699 |
| Test | 2, 12, 18, 20, 22, 30 | 3, 8, 14, 19, 25 | 4,044 |

The notebook skips the 10px tiles (`MIN_TILE = 30`), which is why these add up to less than 23,296.
The board skins behind the test pieces do appear in training.

### Remaking the tiles

From the `training` folder. `make_tiles.py` stops if `tiles/` already exists, so delete it first.

```bash
python -m zipfile -e source_images.zip .
python make_tiles.py
```

## Model input

Anything that uses the model has to prepare squares the same way as training:

- RGB, not BGR. `ImageGrab` already gives RGB, but `cv2.imread` gives BGR
- resized to 64x64 with `tf.image.resize(..., antialias=True)`
- plain 0-255 values, the model does the scaling itself
- in a batch, so one square has the shape `(1, 64, 64, 3)`

The output is 13 probabilities. The highest one is the answer, looked up in `piece_classes.txt`.

## Model

This is run 6, the best one. The notebook now has the run 7 layers below.

Random shift and zoom (up to 10%, only during training), then conv layers of
**32, 64, 64, 128**, each followed by pooling (average after the first, max after the rest),
then dropout 0.2, dense layers of 256 and 128, and 13 outputs. 689,293 parameters.

It trains for up to 50 epochs, stops after 10 without a better `val_loss`, and goes back to the
best epoch. The learning rate is 0.0003.

### Next run (run 7, not trained yet)

Same as run 6, but each of the two middle 3x3 conv layers is now a horizontal one (1x5) followed by
a vertical one (5x1). Together they see a 5x5 area. 705,805 parameters.

The question is whether longer lines help tell apart the skin 18 pieces. The score to beat is 94.3%.

## Results

| Run | Model | Test accuracy | Wrong | Commit |
|---|---|---|---|---|
| 1 | 3 conv layers (32, 64, 128), no shifts or zooms | 90.9% | 366 | `56d53ec6` |
| 2 | 4 conv layers (32, 64, 64, 128), with shifts and zooms | 93.5% | 263 | `0626452e` |
| 3 | 5 conv layers (extra 128), with shifts and zooms | 86.1% | 561 | `e6605059` |
| 4 | 4 smaller conv layers (16, 32, 64, 64), with shifts and zooms, 193,389 parameters | 86.6% | 540 | `a782fdc5` |
| 5 | 5 conv layers (32, 64, 64, 64, 64), 8x8 grid, learning rate 3e-4, 656,269 parameters | 91.0% | 362 | `c41de54b` |
| **6** | **Run 2 conv layers with average pooling first, an extra dense layer of 256, dropout 0.2, learning rate 3e-4, patience 10, 689,293 parameters** | **94.3%** | **229** | `c1a19179` |

Accuracy on each unseen skin:

| Skin | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
|---|---|---|---|---|---|---|
| 2 | 100% | 99.8% | 99.7% | 100% | 99.8% | 100% |
| 12 | 99.4% | 100% | 93.9% | 94.7% | 100% | 100% |
| **18** | 57.9% | 58.9% | 54.4% | 52.1% | 57.8% | 64.0% |
| 20 | 85.1% | 99.8% | 63.5% | 70.7% | 86.4% | 100% |
| 22 | 99.5% | 99.8% | 100% | 99.5% | 99.7% | 99.7% |
| 30 | 100% | 99.8% | 99.5% | 97.6% | 100% | 100% |

Empty squares were 100% in runs 1, 2, 3 and 6, 99.3% in run 4 and 97.7% in run 5.

### What we learned

- **Skin 18 is the weak spot.** Its pieces all share a wide two layer base. Knights and black
  bishops get called pawns, and queens get called kings
- **Adding a 5th layer did not help.** Skin 20 fell apart and black/white mix-ups came back.
  Each setup was only run once, so some of that could be luck
- **Making the layers smaller did not help either.** Run 4 lost most of its points on skins 18
  and 20. 243 of its 540 mistakes were the right piece in the wrong color, mostly white called black
- **Run 4 peaked very early.** Its best `val_loss` was at epoch 2 of 12, so the saved weights had
  barely trained. After that training kept improving but validation did not, which is overfitting
- **The 8x8 grid did not beat run 2.** Run 5 was better than runs 3 and 4, but skin 18 did not
  improve and skin 20 dropped to 86.4%. White rooks called black rooks were 101 of its 362 mistakes.
  It changed the layers and the learning rate together, so we do not know what each one did
- **Run 6 is the best so far.** It never got a color wrong, and skin 18 had its best score yet.
  What is left on skin 18 is queens called kings, and knights called pawns or bishops
- **We do not know what helped run 6.** The average pooling, extra dense layer, dropout, learning rate
  and patience all changed from run 2, and the gain is small (34 tiles), so some of it could be luck
- **Runs 1 and 2 differ in two ways** (the extra layer, and the shifts and zooms), so we do not
  know which one helped
- **Validation is not a good guide.** It was over 99% in every run but run 4 (95.8%), even though
  the test scores were 86% to 94%. Run 6 got 100% on it
- **Do not trust its confidence.** Run 6 is about 95% sure on average even when it is wrong
- **The test score has now been used to choose between models**, so it is a bit optimistic

## Training on the server

The server trains on its CPU, inside Docker. `Dockerfile` is in the main project folder.

Training overwrites `piece_model.keras` and `results/`, so commit anything worth keeping first.

```bash
cd ~/chess-note
git pull

# only if training/tiles is missing
sudo docker run --rm -v "$PWD/training:/app/training" chess-note bash -c "python -m zipfile -e source_images.zip . && python make_tiles.py"

# train, this runs the whole notebook
sudo docker rm -f chess-note
sudo docker run -it --name chess-note -v "$PWD/training:/app/training" chess-note
```

- Only rebuild the image (`sudo docker build -t chess-note .`) if the `Dockerfile` changes
- The terminal stays quiet while it trains. `sudo docker ps -a --filter name=chess-note` shows
  `Up` while it is running and `Exited (0)` when it finished
- `/app/training` only exists inside the container, it is the same folder as `~/chess-note/training`

When it is done:

```bash
git add training/trained.ipynb training/piece_model.keras training/piece_classes.txt training/results
git commit -m "new model"
git pull --no-rebase --no-edit
git push
```

On Windows, use the `chess-note` conda env. It has TensorFlow 2.22.1, but only on the CPU.

## What is next

1. **Test on a real screenshot** from the site being played on: cut the board into 64 squares and
   compare the guesses to the real position. If that works, no more training is needed
2. **Fix `board.py`** so it can use the model:
   - `numpy` is not imported and the `Tile` class does not exist
   - the slice positions are floats, they need to be ints
   - `fen += blankCounter` adds an int to a string
   - it reads the rows and columns backwards for a board seen from white's side
   - blank squares at the end of a row are not written before the `/`
3. If real screenshots go badly:
   - pick validation skins that look less like the training ones
   - add move highlights, coordinates and small color changes to the training tiles
   - train on all 32 skins, and use real screenshots as the test instead

The git repo is still about 500 MB, because the tiles are in its old commits. Shrinking it means
rewriting the history and force pushing.
