import numpy as np
from gnuradio import gr

class blk(gr.sync_block):  
    def __init__(self):  
        gr.sync_block.__init__(self,
            name="Amplitude Detector",
            in_sig=[np.complex64],   # Input signal is complex
            out_sig=[np.float32]     # Output signal is float (amplitude)
        )

    def work(self, input_items, output_items):
        in_sig = input_items[0]
        out_sig = output_items[0]

        # Calculate amplitude (magnitude) for each sample
        out_sig[:] = np.abs(in_sig)


        return len(out_sig)
