"""Screen-space precision dragging without jumps when the modifier changes."""


class PrecisionDrag:
    def __init__(self, position):
        self.previous = tuple(position)
        self.offset = (0., 0.)
        self.precision = False

    def begin_precision(self, anchor=None):
        if anchor is not None:
            self.offset = (anchor[0]-self.previous[0], anchor[1]-self.previous[1])
        self.precision = True

    def update(self, position, fine=False):
        x, y = position
        if fine:
            self.precision = True
            self.offset = (self.offset[0] - .9*(x-self.previous[0]),
                           self.offset[1] - .9*(y-self.previous[1]))
        self.previous = (x, y)
        return x+self.offset[0], y+self.offset[1]
