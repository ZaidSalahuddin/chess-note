from functions import screens
from functions import Board

screen = screens()

screen.screenshot()

screen.findBoard()

board = Board()
board.makeBoard(screen.getBoard())