"""
Class to handle the board
Board class handles game functions, 
"""
class Board():
    
    def __init__(self):
        self.board = np.full((8,8), None) # 8x8 matrix
        self.fen = ""
        self.whiteToMove = True

    # gets and returns the fen
    def getFen(self):
        return self.fen
    
    # sets the board from the given image
    # image is a numpy array of the board
    def makeBoard(self, image):
        # get the length and width of an image
        height, width, _ = image.shape
        tileHeight = height/8
        tileWidth = width/8

        # loop through all of the tiles in the image
        for row in range(8):
            for col in range(8):
                pic = image[tileHeight*row:tileHeight*(row+1), tileWidth*col:tileWidth*(col+1)]
                self.board[row,col] = Tile(pic)
    
    # create a fen notation based on the tile objects
    def boardToFen(self):
        fen = ""
        blankCounter = 0
        for row in range(7, -1, -1):
            for col in range(7, -1, -1):
                letter = self.board[row, col].getFen()

                # check if it is blank
                if letter == "":
                    blankCounter += 1
                    continue
                # if it isnt blank but blanks have been going on for a bit
                # add it as a space
                elif blankCounter > 0:
                    fen += blankCounter
                    blankCounter = 0
                
                fen += letter
            # add a / to the end of each row except the last one
            if row != 0:
                fen += "/"
        fen += " "
        # insert active player here w/b

        # insert which sides can castle here

        # enpassant target square here
        fen += "- "

        # halfmove and full move number
        fen += "0 1"

        return fen 
    
    def findBoardSitRep(self):
        pass