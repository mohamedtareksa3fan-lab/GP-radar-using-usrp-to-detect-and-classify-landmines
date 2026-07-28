import numpy as np
from gnuradio import gr
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

class PlotWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cumulative Averaged Magnitude Plot")

        self.graphWidget = pg.PlotWidget()
        self.setCentralWidget(self.graphWidget)

        self.curve = self.graphWidget.plot(pen='c')
        self.graphWidget.setLabel('left', 'Magnitude')
        self.graphWidget.setLabel('bottom', 'Chunk Index')

        self.avg_magnitudes = []  # Store averaged magnitudes (one per 1000 samples)
        self.chunk_indices = []   # Store chunk indices (0, 1, 2, ...)

    def update_plot(self, avg_magnitude):
        chunk_index = len(self.avg_magnitudes)

        self.avg_magnitudes.append(avg_magnitude)
        self.chunk_indices.append(chunk_index)

        self.curve.setData(self.chunk_indices, self.avg_magnitudes)


class blk(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self,
            name="Cumulative Averaged Magnitude Plot (PyQtGraph)",
            in_sig=[np.complex64],
            out_sig=None
        )

        self.plot_window = None
        self.timer = None

        self.chunk_size = 5000# Average every 5000 samples
        self.chunk_buffer = np.array([])

        self.setup_plot_window()

    def setup_plot_window(self):
        if QtWidgets.QApplication.instance() is None:
            self.app = QtWidgets.QApplication([])  # Only if no QApplication exists
        else:
            self.app = QtWidgets.QApplication.instance()

        self.plot_window = PlotWindow()
        self.plot_window.show()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(100)  # Update plot every 100 ms

    def update_plot(self):
        self.app.processEvents()

    def work(self, input_items, output_items):
        samples = input_items[0]
        magnitude = np.abs(samples)

        # Append new magnitudes to the buffer
        self.chunk_buffer = np.concatenate([self.chunk_buffer, magnitude])

        # Process full chunks
        while len(self.chunk_buffer) >= self.chunk_size:
            chunk = self.chunk_buffer[:self.chunk_size]
            avg_magnitude = np.mean(chunk)

            self.plot_window.update_plot(avg_magnitude)

            # Remove processed chunk from buffer
            self.chunk_buffer = self.chunk_buffer[self.chunk_size:]

        return len(samples)