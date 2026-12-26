import math
import numpy as np
import cv2
from PIL import ImageGrab
from PIL import Image
from enum import Enum
# from board_to_fen.predict import get_fen_from_image

# screen class
# used to define the current screen, as wellas screen functions

class screens():
    def __init__(self):
        self.bbox = (0,0,3200,2000)
        self.screen = None # screen should be the image object
        self.board = None

    # setter that sets the bounding box of the screen
    def setBbox(self, width, height):
        self.bbox = (0, 0, width, height)
    
    # getter for the board
    # returns an image of the board
    def getBoard(self):
        return self.board
    
    
    # grabs the screen based on the bounding box
    def screenshot(self):
        self.screen = np.array(ImageGrab.grab(bbox=self.bbox))
    
    # process to isolate the chessboard from screenshot
    # returns if it got a board or not, as well as the board
    def findBoard(self):
        foundCorner, corners = self.createChessboardMask()
        
        if foundCorner:
            self.applyChessboardMask(corners)
            return True, self.board
        
        return False, None
    
    # image processing that makes black and white image of 
    def createChessboardMask(self):
        #convert to greyscale
        gray = cv2.cvtColor(self.screen, cv2.COLOR_BGR2GRAY)

        # blurs image
        blur = cv2.medianBlur(gray, 7)
        blur = cv2.medianBlur(blur, 5)

        #thresholds image
        _, thresh = cv2.threshold(blur, 180, 255, cv2.THRESH_BINARY)
        
        #inverted image
        inv = cv2.bitwise_not(thresh)

        #finds chessboard corners
        foundCorner, corners = cv2.findChessboardCorners(inv, (7,7))
        return foundCorner, corners

    def applyChessboardMask(self, corners):
        #the mask for the image
        mask = np.zeros_like(self.screen)

        #draw the chessboard area on the mask
        mask = cv2.drawChessboardCorners(mask, (7,7), corners, True)
        
        #extend the mask to the 8x8 sides
        #use corners 0 and 8 for top right square
        #use index -1 and -9 for bottom left
        #print("corners shape",corners)
        #makes the array 2d from 3d
        corners = np.reshape(corners,(49,2))

        #gets the distance from the corners of the corner squares and finds a point 1 diagonal away
        side_length_top = math.dist(corners[0], corners[7])
        side_length_bottom = math.dist(corners[-1], corners[-8])

        top_point = (int(corners[0,0]-side_length_top), int(corners[0,1]-side_length_top))
        bottom_point = (int(corners[-1,0]+side_length_bottom), int(corners[-1,1]+side_length_bottom))

        #drawing a rectagle mask with the previous point
        cv2.rectangle(mask,top_point,bottom_point,(255,255,255),-1)

        #appply mask
        board = cv2.bitwise_and(self.screen,mask)
        board = board[top_point[1]:bottom_point[1], top_point[0]:bottom_point[0]]

        # grayscale the board to maybe fix the fen issues
        # board = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)

        #show the board 
        cv2.imshow("board",board)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        self.board = board

# handles all of the individual tile functions
class Tile():
    def __init__(self, image):
        self.image = image
        self.type = Piece.BLANK
        self.isWhite = True
    
    #setter for the peice type
    def setType(self, type):
        self.type = type
    
    def getFen(self):
        fen = ""
        if self.type == Piece.BLANK:
            return fen
        elif self.type == Piece.PAWN:
            fen = "p"
        elif self.type == Piece.KNIGHT:
            fen = "n"
        elif self.type == Piece.BISHOP:
            fen = "b"
        elif self.type == Piece.ROOK:
            fen = "r"
        elif self.type == Piece.QUEEN:
            fen = "q"
        elif self.type == Piece.KING:
            fen = "k"
        
        if self.isWhite:
            fen.upper()
        
        return fen
            
    def idSquare(self, square):
        # this should run some sort of machine learning or 
        # image detetction to detect what chess peice the square is
        pass

# class that handles board images and creates a board object from it
# can ID boards, and create a fen out of it
# ids position and best move and stuff etc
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

class Piece(Enum):
    BLANK = 0
    PAWN = 1
    KNIGHT = 2
    BISHOP = 3
    ROOK = 4
    QUEEN = 5
    KING = 6