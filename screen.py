import numpy as np
import cv2
from PIL import ImageGrab
from PIL import Image

"""
Class to handle screen images
takes image of the board and converts it into a workable game fen
"""
class screen():
    def __init__(self):
        self.bbox = (0,0,3200,2000)
        self.screen = None # screen should be the image object
        self.board = None
        self.debug = False # set to True to pop up a window showing the cropped board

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
        foundCorner, corners = self.create_chessboard_mask()

        if foundCorner:
            self.apply_chessboard_mask(corners)
            return True, self.board
        
        return False, None
    
    # image processing that makes black and white image of 
    def create_chessboard_mask(self):
        #convert to greyscale (ImageGrab gives RGB, not BGR)
        gray = cv2.cvtColor(self.screen, cv2.COLOR_RGB2GRAY)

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

    def apply_chessboard_mask(self, corners):
        #makes the array 2d from 3d
        corners = np.reshape(corners,(49,2))

        # findChessboardCorners can list the corners starting from any end,
        # so use the min/max of all of them instead of assuming corners[0] is top left
        x_min, y_min = corners.min(axis=0)
        x_max, y_max = corners.max(axis=0)

        # the 7x7 inner corners span 6 squares, so this is the size of one square
        square_w = (x_max - x_min) / 6
        square_h = (y_max - y_min) / 6

        # extend out one square on every side to get the full 8x8 board
        # clamp to the screen edges so the slice never goes negative
        height, width = self.screen.shape[:2]
        left = max(int(x_min - square_w), 0)
        top = max(int(y_min - square_h), 0)
        right = min(int(x_max + square_w), width)
        bottom = min(int(y_max + square_h), height)

        # crop the board out of the screenshot
        # (the old mask + bitwise_and did the same thing as this crop)
        board = self.screen[top:bottom, left:right]

        #show the board only when debugging, since waitKey(0) blocks until a key is pressed
        if self.debug:
            cv2.imshow("board", cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        self.board = board